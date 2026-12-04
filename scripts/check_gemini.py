import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    if not os.environ.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set; nothing was tested.")
        return 2
    from chatbot_logic.llm import GeminiAnswerer

    answer = GeminiAnswerer().answer("How many people are there?", {"object_counts": {"person": 4, "bus": 1}})
    if not answer:
        print("The live Gemini call failed. See the warning above.")
        return 1
    print(f"Live call succeeded: {answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
