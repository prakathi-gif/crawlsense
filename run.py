"""Start the dashboard:  python run.py   (add --no-browser or --port 8001)"""
import argparse
import threading
import webbrowser

from crawlsense.server import app, shared


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    try:
        shared()
    except SystemExit:
        raise
    except Exception as err:
        raise SystemExit(f"Could not load the trained models ({err}).\n"
                         "Your library versions probably differ. Run:  python train.py")
    url = f"http://127.0.0.1:{args.port}"
    print(f"CrawlSense is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
