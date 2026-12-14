#!/usr/bin/env python3
"""Cross-platform tests for 知音 (Zhiyin): platforms.py, ime/server.py daemon,
Windows PIME front end, Linux IBus front end (when gi/IBus is available),
and llama.cpp backend API check (when llama-cpp-python is installed).

Runs with stdlib unittest alone and requires no network or large data files:
a tiny synthetic McBopomofo lexicon is built in a temporary directory.

Usage:
  python3 -m unittest -v tests/test_cross_platform.py
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZHIYIN_DIR = os.path.join(REPO, "zhiyin")
PIME_DIR = os.path.join(REPO, "ime", "windows", "pime")
IBUS_DIR = os.path.join(REPO, "ime", "linux", "ibus")

for p in (ZHIYIN_DIR, PIME_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import platforms  # noqa: E402
import zhiyin_pime  # noqa: E402


def write_synthetic_data(data_dir):
    """Write a minimal McBopomofo lexicon so engine.Engine runs offline."""
    mc = os.path.join(data_dir, "mcbopomofo")
    os.makedirs(mc, exist_ok=True)
    with open(os.path.join(mc, "BPMFBase.txt"), "w", encoding="utf-8") as f:
        f.write(
            "我 ㄨㄛˇ wo3 ji3 big5\n"
            "不 ㄅㄨˋ bu4 1j4 big5\n"
            "知 ㄓ zhi 5 big5\n"
            "道 ㄉㄠˋ dao4 2l4 big5\n"
            "你 ㄋㄧˇ ni3 su3 big5\n"
            "好 ㄏㄠˇ hao3 cl3 big5\n"
            "嗎 ㄇㄚ˙ ma5 a87 big5\n"
            "的 ㄉㄜ˙ de5 2k7 big5\n"
            "是 ㄕˋ shi4 g4 big5\n"
        )
    with open(os.path.join(mc, "BPMFMappings.txt"), "w", encoding="utf-8") as f:
        f.write(
            "我不知道 ㄨㄛˇ ㄅㄨˋ ㄓ ㄉㄠˋ\n"
            "我不到 ㄨㄛˇ ㄅㄨˋ ㄉㄠˋ\n"
            "你好 ㄋㄧˇ ㄏㄠˇ\n"
            "你好嗎 ㄋㄧˇ ㄏㄠˇ ㄇㄚ˙\n"
            "知道 ㄓ ㄉㄠˋ\n"
            "不是 ㄅㄨˋ ㄕˋ\n"
        )
    with open(os.path.join(mc, "phrase.occ"), "w", encoding="utf-8") as f:
        f.write(
            "我不知道 5000\n"
            "我不到 100\n"
            "你好 8000\n"
            "你好嗎 1200\n"
            "知道 4000\n"
            "不是 3000\n"
            "你 6000\n"
            "我 9000\n"
            "好 5000\n"
            "是 7000\n"
        )


def start_test_daemon(tmp_dir):
    """Launch ime/server.py --no-lm in a subprocess against synthetic data."""
    data_dir = os.path.join(tmp_dir, "data")
    write_synthetic_data(data_dir)
    sock_path = os.path.join(tmp_dir, "engine.sock")
    personal_path = os.path.join(tmp_dir, "personal.json")
    env = os.environ.copy()
    env["ZHIYIN_DATA"] = data_dir
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable,
            os.path.join(REPO, "ime", "server.py"),
            "--no-lm",
            "--no-log",
            "--socket",
            sock_path,
            "--personal",
            personal_path,
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    deadline = time.monotonic() + 15.0
    last_err = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
            raise RuntimeError(f"server.py exited early ({proc.returncode}):\n{out}")
        try:
            reply = platforms.request({"op": "ping"}, timeout=0.5, path=sock_path)
            if reply.get("ok"):
                return proc, sock_path
        except (OSError, ValueError) as exc:
            last_err = exc
        time.sleep(0.1)
    proc.terminate()
    out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
    raise RuntimeError(f"server.py did not respond in time ({last_err!r}):\n{out}")


class FakeKeyEvent:
    """Minimal PIME KeyEvent stub for testing ZhiyinTextService."""

    def __init__(self, keyCode=0, charCode=0, shift=False, ctrl=False, alt=False, caps=False):
        self.keyCode = keyCode
        self.charCode = charCode
        self._mods = {
            zhiyin_pime.VK_SHIFT: shift,
            0x11: ctrl,  # VK_CONTROL
            0x12: alt,   # VK_MENU
        }
        self._toggled = {zhiyin_pime.VK_CAPITAL: caps}

    def isKeyDown(self, vk):
        return bool(self._mods.get(vk, False))

    def isKeyToggled(self, vk):
        return bool(self._toggled.get(vk, False))


class TestPlatforms(unittest.TestCase):
    def test_support_dir_is_absolute(self):
        self.assertTrue(os.path.isabs(platforms.SUPPORT))
        self.assertTrue(os.path.isabs(platforms.OLD_SUPPORT))
        self.assertNotEqual(platforms.SUPPORT, platforms.OLD_SUPPORT)

    def test_hardware_uuid_returns_str(self):
        hw = platforms.hardware_uuid()
        self.assertIsInstance(hw, str)

    def test_file_lock_blocks_second_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = os.path.join(tmp, "test.lock")
            f = open(lock_path, "a+b")
            try:
                self.assertTrue(platforms.try_lock(f))
                # A second process must fail to acquire the same lock.
                code = (
                    f"import sys; sys.path.insert(0, {ZHIYIN_DIR!r}); import platforms; "
                    f"f = open({lock_path!r}, 'a+b'); "
                    f"ok = platforms.try_lock(f); "
                    f"platforms.unlock(f) if ok else f.close(); "
                    f"sys.exit(0 if not ok else 1)"
                )
                rc = subprocess.run([sys.executable, "-c", code], check=False).returncode
                self.assertEqual(rc, 0, "second process unexpectedly acquired held lock")
            finally:
                platforms.unlock(f)

            # After unlock, a second process must succeed.
            code_after = (
                f"import sys; sys.path.insert(0, {ZHIYIN_DIR!r}); import platforms; "
                f"f = open({lock_path!r}, 'a+b'); "
                f"ok = platforms.try_lock(f); "
                f"platforms.unlock(f) if ok else f.close(); "
                f"sys.exit(0 if ok else 1)"
            )
            rc_after = subprocess.run([sys.executable, "-c", code_after], check=False).returncode
            self.assertEqual(rc_after, 0, "second process failed to acquire released lock")

    def test_listen_and_request_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            sock_path = os.path.join(tmp, "roundtrip.sock")

            class Handler(platforms.socketserver.StreamRequestHandler if hasattr(platforms, "socketserver") else __import__("socketserver").StreamRequestHandler):
                def handle(self):
                    if self.server.token is not None:
                        auth = json.loads(self.rfile.readline() or b"{}")
                        if auth.get("op") != "auth" or auth.get("token") != self.server.token:
                            self.wfile.write(b'{"ok": false}\n')
                            return
                        self.wfile.write(b'{"ok": true}\n')
                        self.wfile.flush()
                    req = json.loads(self.rfile.readline() or b"{}")
                    self.wfile.write((json.dumps({"ok": True, "echo": req}) + "\n").encode())
                    self.wfile.flush()

            srv = platforms.listen(Handler, path=sock_path)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            try:
                reply = platforms.request({"op": "hello"}, timeout=2, path=sock_path)
                self.assertEqual(reply, {"ok": True, "echo": {"op": "hello"}})

                if platforms.WINDOWS:
                    # Wrong token must be refused on Windows TCP endpoint.
                    with open(platforms.endpoint_file(sock_path), encoding="utf-8") as ef:
                        ep = json.load(ef)
                    with socket.create_connection(("127.0.0.1", int(ep["port"])), timeout=2) as c:
                        c.sendall(b'{"op": "auth", "token": "wrong"}\n')
                        resp = json.loads(c.makefile("rb").readline())
                        self.assertFalse(resp.get("ok"))
            finally:
                srv.shutdown()
                srv.server_close()
                platforms.clear_endpoint(sock_path)


class TestDaemonAndPIME(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.proc, cls.sock_path = start_test_daemon(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        try:
            platforms.request({"op": "shutdown"}, timeout=2, path=cls.sock_path)
        except (OSError, ValueError):
            pass
        try:
            cls.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls.proc.terminate()
            cls.proc.wait(timeout=5)
        if cls.proc.stdout:
            cls.proc.stdout.close()
        cls._tmp.cleanup()

    def test_daemon_rank_and_commit(self):
        reply = platforms.request(
            {"op": "rank", "symbols": "ㄨㄅㄓㄉ", "context": None},
            timeout=5,
            path=self.sock_path,
        )
        self.assertTrue(reply.get("ok"))
        self.assertIn("我不知道", reply.get("candidates", []))

        commit = platforms.request(
            {"op": "commit", "word": "我不知道", "context": None},
            timeout=5,
            path=self.sock_path,
        )
        self.assertTrue(commit.get("ok"))

    def test_pime_compose_and_commit(self):
        client = zhiyin_pime.DaemonClient(socket_path=self.sock_path)
        svc = zhiyin_pime.ZhiyinTextService(client=None, daemon=client)
        try:
            for ch in "j152":  # ㄨ ㄅ ㄓ ㄉ
                ev = FakeKeyEvent(keyCode=ord(ch.upper()), charCode=ord(ch))
                self.assertTrue(svc.onKeyDown(ev))
            self.assertEqual(svc._composition, "ㄨㄅㄓㄉ")
            self.assertIn("我不知道", svc._candidates)

            enter = FakeKeyEvent(keyCode=zhiyin_pime.VK_RETURN, charCode=13)
            self.assertTrue(svc.onKeyDown(enter))
            self.assertEqual(svc._commit, "我不知道")
            self.assertEqual(svc._composition, "")
        finally:
            client.close()

    def test_pime_punctuation_commits_word_and_punct_in_one_call(self):
        client = zhiyin_pime.DaemonClient(socket_path=self.sock_path)
        svc = zhiyin_pime.ZhiyinTextService(client=None, daemon=client)
        try:
            self.assertTrue(svc.onKeyDown(FakeKeyEvent(keyCode=ord("S"), charCode=ord("s"))))  # ㄋ
            self.assertTrue(svc.onKeyDown(FakeKeyEvent(keyCode=ord("C"), charCode=ord("c"))))  # ㄏ -> 你好
            self.assertIn("你好", svc._candidates)

            # '<' commits top candidate + '，' in a single setCommitString call.
            self.assertTrue(svc.onKeyDown(FakeKeyEvent(keyCode=0xBC, charCode=ord("<"), shift=True)))
            self.assertEqual(svc._commit, "你好，")
            self.assertEqual(svc._composition, "")
        finally:
            client.close()

    def test_pime_edge_keys(self):
        client = zhiyin_pime.DaemonClient(socket_path=self.sock_path)
        svc = zhiyin_pime.ZhiyinTextService(client=None, daemon=client)
        try:
            # Lone tone key (3 = ˇ) when not composing must pass through.
            self.assertFalse(svc.onKeyDown(FakeKeyEvent(keyCode=ord("3"), charCode=ord("3"))))
            self.assertEqual(svc._composition, "")

            # While composing, non-char key (Home: charCode == 0) must not be eaten
            # by SHIFT_DIGITS: it commits the current word and returns False (pass-through).
            self.assertTrue(svc.onKeyDown(FakeKeyEvent(keyCode=ord("S"), charCode=ord("s"))))
            self.assertEqual(svc._composition, "ㄋ")
            self.assertFalse(svc.onKeyDown(FakeKeyEvent(keyCode=0x24, charCode=0)))  # VK_HOME
            self.assertEqual(svc._commit, "你")
            self.assertEqual(svc._composition, "")

            # Esc cancels composition without committing.
            svc._commit = ""
            self.assertTrue(svc.onKeyDown(FakeKeyEvent(keyCode=ord("S"), charCode=ord("s"))))
            self.assertEqual(svc._composition, "ㄋ")
            self.assertTrue(svc.onKeyDown(FakeKeyEvent(keyCode=zhiyin_pime.VK_ESCAPE, charCode=27)))
            self.assertEqual(svc._composition, "")
            self.assertEqual(svc._commit, "")
        finally:
            client.close()


class TestIBusImport(unittest.TestCase):
    def test_ibus_module_imports_when_gi_available(self):
        try:
            import gi
            gi.require_version("IBus", "1.0")
            from gi.repository import IBus  # noqa: F401
        except (ImportError, ValueError):
            self.skipTest("gi / IBus 1.0 not installed on this runner")
        if IBUS_DIR not in sys.path:
            sys.path.insert(0, IBUS_DIR)
        import ibus_zhiyin  # noqa: E402
        self.assertIn("j", ibus_zhiyin.DACHEN)
        self.assertEqual(ibus_zhiyin.DACHEN["j"], "ㄨ")


class TestLlamaBackendAPI(unittest.TestCase):
    def test_llama_cpp_has_kv_unified_when_installed(self):
        try:
            import llama_cpp as ll
        except ImportError:
            self.skipTest("llama-cpp-python not installed")
        cparams = ll.llama_context_default_params()
        self.assertTrue(
            hasattr(cparams, "kv_unified"),
            f"llama-cpp-python {getattr(ll, '__version__', '?')} lacks kv_unified",
        )


if __name__ == "__main__":
    unittest.main()
