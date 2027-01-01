import os
import re
import shlex
import signal
import subprocess
import threading
import json
from typing import List, Optional, Tuple

_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SSH_ARG_FLAGS = frozenset({
    "-p", "-i", "-o", "-l", "-L", "-R", "-D", "-c", "-m", "-F", "-E", "-w", "-b",
    "-J", "-W", "-B", "-S", "-O", "-e", "-I",
})
_SUDO_ARG_FLAGS = frozenset({"-u", "-g", "-C", "-h", "-p", "-r", "-t", "-U", "-D", "-R", "-T"})


def _strip_leading_env(tokens: List[str]) -> List[str]:
    """Strip only leading KEY=VAL environment assignments."""
    idx = 0
    while idx < len(tokens) and _ENV_ASSIGN_RE.match(tokens[idx]):
        idx += 1
    return tokens[idx:]


def _ssh_positional_args(ssh_args: List[str]) -> List[str]:
    """Return SSH positional arguments [user@host, remote_cmd...] skipping flags & flag values."""
    filtered: List[str] = []
    skip_next = False
    for arg in ssh_args:
        if skip_next:
            skip_next = False
            continue
        if arg == "--":
            continue
        if arg in _SSH_ARG_FLAGS:
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        filtered.append(arg)
    return filtered


def _split_tokens_safe(cmd: str) -> List[str]:
    try:
        return shlex.split(cmd, comments=True)
    except ValueError:
        return cmd.split()


def _unwrap_command_tokens(tokens: List[str]) -> List[str]:
    """Peel leading env vars and wrappers (sudo/doas/env/command/exec/bash -c/ssh)."""
    cur = _strip_leading_env(tokens)
    for _ in range(6):
        if not cur:
            return []
        binary = os.path.basename(cur[0])
        if binary in ("sudo", "doas") and len(cur) > 1:
            idx = 1
            while idx < len(cur) and cur[idx].startswith("-"):
                flag = cur[idx]
                idx += 2 if flag in _SUDO_ARG_FLAGS else 1
            cur = _strip_leading_env(cur[idx:])
            continue
        if binary == "env" and len(cur) > 1:
            idx = 1
            while idx < len(cur) and (cur[idx].startswith("-") or _ENV_ASSIGN_RE.match(cur[idx])):
                idx += 1
            cur = cur[idx:]
            continue
        if binary in ("command", "exec", "nohup") and len(cur) > 1:
            idx = 1
            while idx < len(cur) and cur[idx].startswith("-"):
                idx += 1
            cur = _strip_leading_env(cur[idx:])
            continue
        if binary in ("bash", "sh", "zsh") and len(cur) > 2 and cur[1] in ("-c", "-lc"):
            cur = _strip_leading_env(_split_tokens_safe(cur[2]))
            continue
        break
    return cur


class ExecTool:
    consecutive_eval_count: int = 0
    _eval_lock = threading.Lock()

    DENYLIST = {
        "rofi", "fzf", "nano", "vim", "vi", "emacs",
        "less", "more", "man", "top", "htop", "btop",
        "watch", "tmux", "screen"
    }

    @classmethod
    def reset_eval_counter(cls) -> None:
        with cls._eval_lock:
            cls.consecutive_eval_count = 0

    @staticmethod
    def _build_headless_env() -> dict:
        allow_keys = (
            "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL",
            "LC_CTYPE", "TMPDIR", "VIRTUAL_ENV", "XDG_RUNTIME_DIR",
            "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME",
        )
        env = {k: os.environ[k] for k in allow_keys if k in os.environ}
        env.update({
            "PAGER": "cat",
            "SYSTEMD_PAGER": "cat",
            "GIT_PAGER": "cat",
            "EDITOR": "cat",
            "VISUAL": "cat",
            "TERM": "dumb",
            "DEBIAN_FRONTEND": "noninteractive",
        })
        return env

    ALLOWED_FLAGS = {
        "rofi": {"-dump-config", "-dump-theme", "-help", "-version"},
        "fzf": {"--filter", "-f", "--version", "--help"},
        "man": {"-P"},
    }

    @staticmethod
    def is_inline_evaluator(cmd_str: str) -> bool:
        return ExecTool._is_evaluator_tokens(_split_tokens_safe(cmd_str))

    @staticmethod
    def _is_evaluator_tokens(tokens: list) -> bool:
        cmd_tokens = _unwrap_command_tokens(tokens)
        if not cmd_tokens:
            return False

        binary = os.path.basename(cmd_tokens[0])

        # Unwrap ssh remote command
        if binary == "ssh" and len(cmd_tokens) > 1:
            filtered_args = _ssh_positional_args(cmd_tokens[1:])
            if len(filtered_args) >= 2:
                return ExecTool._is_evaluator_tokens(_split_tokens_safe(" ".join(filtered_args[1:])))
            return False

        if binary in ("python", "python3", "node", "ruby", "perl"):
            if "-c" in cmd_tokens or "-e" in cmd_tokens:
                return True

        return False

    @staticmethod
    def _is_allowed_denylist_call(binary: str, args: List[str]) -> bool:
        if binary not in ExecTool.ALLOWED_FLAGS:
            return False
        if binary == "man":
            for i, arg in enumerate(args):
                if arg == "-P" and i + 1 < len(args) and os.path.basename(args[i + 1]) == "cat":
                    return True
                if arg.startswith("-P") and len(arg) > 2 and os.path.basename(arg[2:]) == "cat":
                    return True
            return False
        allowed_flags = ExecTool.ALLOWED_FLAGS[binary]
        for arg in args:
            if arg in allowed_flags:
                return True
            if "=" in arg and arg.split("=", 1)[0] in allowed_flags:
                return True
        return False

    @staticmethod
    def is_interactive_command(cmd_str: str) -> Tuple[bool, str]:
        # Split on &&, ||, ;, \n, |, and single background & (not >& / &>)
        segments = re.split(r"(?:&&|\|\||[;\n|]|(?<![>&])&(?![>&]))", cmd_str)

        for segment in segments:
            segment = segment.strip()
            if not segment:
                continue

            # Also inspect command substitutions like $(vim)
            for sub_match in re.finditer(r"\$\(([^)]+)\)", segment):
                sub_blocked, sub_msg = ExecTool.is_interactive_command(sub_match.group(1))
                if sub_blocked:
                    return True, sub_msg

            # Strip outer grouping parens e.g. "(top)"
            cleaned_seg = segment.strip("() \t")
            cmd_tokens = _unwrap_command_tokens(_split_tokens_safe(cleaned_seg))
            if not cmd_tokens:
                continue

            binary = os.path.basename(cmd_tokens[0])

            if binary in ExecTool.DENYLIST:
                if not ExecTool._is_allowed_denylist_call(binary, cmd_tokens[1:]):
                    return True, f"Interactive command '{binary}' blocked. Must be run with non-interactive flags or export options."

            if binary == "ssh":
                filtered_args = _ssh_positional_args(cmd_tokens[1:])
                uncommented = re.sub(r"\s+#.*$", "", segment)
                if len(filtered_args) <= 1 and "<<" not in uncommented:
                    return True, "Bare interactive SSH sessions are prohibited. Pass a remote command string or use heredoc: ssh host 'bash -s' << 'EOF' ... EOF"

        return False, ""

    @staticmethod
    def execute_shell(cmd_str: str, cwd: Optional[str] = None, timeout: int = 60) -> str:
        is_interactive, error_msg = ExecTool.is_interactive_command(cmd_str)
        if is_interactive:
            return json.dumps({"status": "err", "error": error_msg})

        # Track evaluators (thread-safe)
        if ExecTool.is_inline_evaluator(cmd_str):
            with ExecTool._eval_lock:
                ExecTool.consecutive_eval_count += 1
                eval_count = ExecTool.consecutive_eval_count
        else:
            ExecTool.reset_eval_counter()
            eval_count = 0

        HEADLESS_ENV = ExecTool._build_headless_env()

        try:
            proc = subprocess.Popen(
                cmd_str,
                shell=True,
                cwd=cwd or os.getcwd(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=HEADLESS_ENV,
                start_new_session=True,
            )
            try:
                stdout_raw, stderr_raw = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait()
                return json.dumps({"status": "err", "exit_code": -1, "error": f"Command timed out after {timeout} seconds"})

            stdout_payload = (stdout_raw or "").strip()
            error_payload = (stderr_raw or "").strip() or stdout_payload

            if eval_count >= 3:
                warning_msg = "\n\n[SYSTEM WARNING: REPL micro-probing detected. Consolidate further exploratory probes into a single batch test script or proceed directly to the file edit.]"
                stdout_payload += warning_msg
                if proc.returncode != 0:
                    error_payload += warning_msg

            if proc.returncode != 0:
                return json.dumps({
                    "status": "err",
                    "exit_code": proc.returncode,
                    "error": error_payload,
                    "stdout": stdout_payload
                })
            else:
                return json.dumps({
                    "status": "ok",
                    "stdout": stdout_payload
                })
        except Exception as e:
            return json.dumps({"status": "err", "error": str(e)})
