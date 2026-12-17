"""Retired B1 launcher. Its historical VS experiments remain available as evidence."""
from .runtime import OUT, configure, read


def main():
    configure()
    report = OUT / "b0_eguard_cpu.json"
    if report.is_file():
        result = read(report)
        print(f"v4.1 Phase A: {result['status']}, selected={result['selected']}")
    print("The v4 B1 VS sweep is retired. No experiments launched.")


if __name__ == "__main__":
    main()
