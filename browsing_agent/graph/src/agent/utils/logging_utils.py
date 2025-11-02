import json
import textwrap

def log_block(label: str, content: str, color: str = None, max_len: int = 400):
    """
    Pretty logging with optional ANSI color and truncation.
    The 'color' argument is optional — used only for CLI styling.
    """
    colors = {
        "red": "\033[91m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "blue": "\033[94m",
        "magenta": "\033[95m",
        "cyan": "\033[96m",
        "reset": "\033[0m",
    }

    color_prefix = colors.get(color, "")
    color_reset = colors["reset"] if color else ""

    print(f"\n{color_prefix}—— {label} ————————————————————————————{color_reset}")

    # Hide big JSON blobs or truncate
    if isinstance(content, (dict, list)):
        content = json.dumps(content, indent=2)

    if content.strip().startswith("{") and len(content) > 200:
        try:
            parsed = json.loads(content)
            summary = parsed.get("message") or parsed.get("error") or "JSON data"
            print(f"{color_prefix}{summary}{color_reset}")
        except Exception:
            short = textwrap.shorten(content, width=max_len)
            print(f"{color_prefix}{short}{color_reset}")
    else:
        short = textwrap.shorten(str(content), width=max_len)
        print(f"{color_prefix}{short}{color_reset}")

    print(f"{color_prefix}———————————————————————————————{color_reset}")
