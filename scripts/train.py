from pathlib import Path
import argparse

from safe_grid_rl.train import train_a2c, evaluate_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--global-curves", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/a2c_voltvar"))
    args = parser.parse_args()
    model_path = train_a2c(
        args.timesteps,
        args.learning_rate,
        not args.global_curves,
        args.output,
    )
    print(evaluate_model(model_path))


if __name__ == "__main__":
    main()
