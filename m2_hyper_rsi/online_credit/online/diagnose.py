from source import trace
from rules import build, Rule

if __name__ == "__main__":
    for parent in ("training", "transfer"):
        c = build(parent, Rule(True, True), trace=True)
        print(parent, len(c.splitlines()))
        trace("trajectory_" + parent, c, 873703)
