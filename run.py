import argparse

from src.model import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solar generation forecasting for Germany")
    parser.add_argument("--demo", action="store_true", help="run on synthetic data")
    run(parser.parse_args().demo)
