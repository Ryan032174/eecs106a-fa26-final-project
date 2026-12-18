"""Train a PPO tracking policy through the reorganized ppo package."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppo.train import *

if __name__ == "__main__":
    main()
