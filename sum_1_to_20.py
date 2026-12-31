"""Calculate the sum of all integers from 1 to 20 and write it to /app/answer.txt."""

OUTPUT_PATH = "/app/answer.txt"


def calculate_sum(start: int, end: int) -> int:
    """Return the sum of every integer from start to end, inclusive."""
    total = 0
    for n in range(start, end + 1):
        total += n
    return total


def write_result(value: int, path: str) -> None:
    """Write the integer result to the given file path."""
    with open(path, "w") as f:
        f.write(str(value))


def main() -> None:
    result = calculate_sum(1, 20)
    write_result(result, OUTPUT_PATH)
    print(f"Sum of 1..20 = {result} (written to {OUTPUT_PATH})")


if __name__ == "__main__":
    main()
