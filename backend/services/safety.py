"""Unsafe-pattern blocklist shared by Mode 1 and custom C++. A static filter, NOT a sandbox."""
import re

BLOCKED = [
    (r"\b(system|popen|pclose|fork|vfork|posix_spawn\w*|exec\w*|dlopen|dlsym|fopen|ifstream|ofstream|getenv|syscall)\b", "process/system/file call"),
    (r"\b(asm|__asm__|__asm|_asm)\b", "inline assembly"),
    (r"\bfilesystem\b|\bfstream\b|\bcstdlib\b|\bstdlib\.h\b", "filesystem/cstdlib"),
    (r"\b(socket|connect|sendto|recvfrom|getaddrinfo)\b|\bsys/socket\.h\b|\bnetinet/|\barpa/|\bnetdb\.h\b|\bunistd\.h\b", "network/socket access"),
    (r"__has_include|\.incbin|\bincbin\b", "file-reading construct"),
]

# Numbers (digit separators) and literals are matched so a "/*" inside them is not mistaken for a comment.
_TOKEN = re.compile(r"""\b\d[\w']*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|(?P<comment>//[^\n]*|/\*.*?\*/)""", re.S)


def find_blocked(code: str) -> str | None:
    for pat, why in BLOCKED:
        m = re.search(pat, code)
        if m:
            return f"blocked pattern '{m.group(0)}' ({why})"
    return None


def check_kernel(code: str) -> str | None:
    """Blocklist for an AI-written kernel header. Comments are ignored so prose like 'system' is not rejected."""
    code = code.replace("\\\n", "")
    if re.search(r'R"|%:|##', code):
        return "blocked construct (raw string, digraph or token pasting)"
    return find_blocked(_TOKEN.sub(lambda m: " " if m["comment"] else m[0], code))
