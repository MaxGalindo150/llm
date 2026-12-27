"""Checks for an exported tokenizer. Exits with an error if any check fails.

Usage:
    python src/tokenizer/check_tokenizer.py artifacts/tokenizer/v1/tokenizer.json
"""

import random
import sys
import unicodedata
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from force_tokens import emojis_from_file

path = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/tokenizer/v1/tokenizer.json")
tok = Tokenizer.from_file(str(path))


def ids(text):
    return tok.encode(text, add_special_tokens=False).ids


def pieces(text):
    return [tok.decode([i]) for i in ids(text)]


failures = []


def check(name, condition):
    if not condition:
        failures.append(name)
        print(f"FALLA: {name}")


# vocabulary and special tokens
check("vocabulario de 49,152", tok.get_vocab_size() == 49_152)
check("49,152 es multiplo de 128", tok.get_vocab_size() % 128 == 0)
for i, name in enumerate(
    ["<|endoftext|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end_turn|>"]
):
    check(f"id de {name} es {i}", tok.token_to_id(name) == i)
check("26 tokens reservados", all(tok.token_to_id(f"<|reserved_{i}|>") == 6 + i for i in range(26)))

# every 1-3 digit string is a single token and always splits the same way
check(
    "todos los grupos de 1 a 3 digitos son un token",
    all(len(ids(f"{n:0{k}d}")) == 1 for k in (1, 2, 3) for n in range(10**k)),
)
check("1234567 -> 123 456 7", pieces("1234567") == ["123", "456", "7"])
check("$1,250.50 -> $ 1 , 250 . 50", pieces("$1,250.50") == ["$", "1", ",", "250", ".", "50"])

# curated emojis are single tokens, with and without a leading space
with_space, no_space = emojis_from_file(Path(__file__).resolve().parent / "emojis_chat_es.txt")
check("emojis curados son un token", all(len(ids(e)) == 1 for e in with_space + no_space))
check("emojis curados con espacio son un token", all(len(ids(" " + e)) == 1 for e in with_space))

# Spanish specifics
check("¿ se separa de la palabra", pieces("¿Cómo")[0] == "¿")
check("NFC: e + acento combinado == é", ids("cafe\u0301") == ids("café"))
check(
    "ñ y tildes sobreviven",
    tok.decode(ids("Ñandú, canción, pingüino")) == "Ñandú, canción, pingüino",
)

# round trip on varied text, including a fuzz test
samples = [
    "",
    " ",
    "\n\n  \t",
    "Hola, ¿qué tal? ¡Todo bien! 😊",
    "https://ejemplo.com/ruta?x=1&y=2#frag",
    "日本語のテキスト",
    "cafe\u0301 en la esquina",
    "😂😂😂👍🏽🙏🏽❤️",
    "a" * 5000,
]
rng = random.Random(0)
alphabet = "abcdefghijklmnopqrstuvwxyzáéíóúüñÁÉÍÓÚÑ0123456789 .,;:!?¿¡()-_/\n\t😂🙏❤️日本語€$%&"
samples += ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 200))) for _ in range(2000)]
bad = [s for s in samples if tok.decode(ids(s)) != unicodedata.normalize("NFC", s)]
check(f"ida y vuelta en {len(samples)} textos", not bad)

# behavior to know about: special-token strings written in the text become the special tokens
check(
    "un '<|endoftext|>' escrito en el texto se vuelve el token especial",
    ids("hola <|endoftext|>")[-1] == 0,
)

if failures:
    print(f"\n{len(failures)} comprobaciones fallaron")
    sys.exit(1)
print(f"todas las comprobaciones pasaron ({path})")
