"""Put the messages and the saved predictions into one HTML file: page/index.html.

Run after evaluate.py: python build_page.py
"""
import json

from evaluate import HERE, read_csv
from tone import LABELS


def main():
    predictions = json.loads((HERE / "results" / "predictions.json").read_text(encoding="utf-8"))
    messages = [{**{k: r[k] for k in ("id", "topic", "label", "text")}, "models": predictions[r["id"]]}
                for r in read_csv("messages.csv")]
    data = json.dumps({"labels": LABELS, "messages": messages}).replace("<", "\\u003c")
    page = (HERE / "page" / "template.html").read_text(encoding="utf-8").replace("__DATA__", data)
    (HERE / "page" / "index.html").write_text(page, encoding="utf-8")
    print("Open page/index.html in a browser.")


if __name__ == "__main__":
    main()
