<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>StormDeck — Severe Weather Model Viewer</title>
  <style>
    :root {
      --bg: #11161d;
      --panel: #1b222c;
      --panel-alt: #242d3a;
      --accent: #2b82d9;
      --text: #eef2f6;
      --muted: #9aa7b8;
      --border: #2e3948;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); display: flex; flex-direction: column; height: 100vh; overflow: hidden;
    }
    .navbar {
      height: 48px; background: #141921; border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between; padding: 0 14px; flex-shrink: 0;
    }
    .brand { font-weight: 800; letter-spacing: 0.5px; font-size: 16px; color: #fff; }
    .brand span { color: var(--accent); }
    .tz-toggle { display: flex; gap: 6px; align-items: center; font-size: 13px; color: var(--muted); }
    .tz-btn {
      background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
      border-radius: 4px; padding: 4px 10px; cursor: pointer; font-size: 12px; font-weight: 600;
    }
    .tz-btn.active { background: var(--accent); border-color: var(--accent); color: #fff; }

    .workspace { display: flex; flex: 1; overflow: hidden; }
    .sidebar {
      width: 310px; background: var(--panel); border-right: 1px solid var(--border);
      display: flex; flex-direction: column; padding: 10px; gap: 10px; overflow-y: auto; flex-shrink: 0;
    }
    .field-row { display: grid; grid-template-columns: 60px 1fr; align-items: center; gap: 6px; }
    .field-label { font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; }
    .pill-btn, select, .search-box {
      width: 100%; background: var(--accent); color: #fff; border: none; border-radius: 4px;
      padding: 8px 10px; font-size: 13px; font-weight: 700; cursor: pointer; text-align: center;
    }
    select, .search-box {
      background: var(--panel-alt); border: 1px solid var(--border); font-weight: 500; text-align: left; cursor: pointer;
    }
    .search-box { cursor: text; }
    .run-row { display: grid; grid-template-columns: 32px 1fr 32px; gap: 4px; }
    .icon-btn {
      background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
      border-radius: 4px; cursor: pointer; font-weight: 700; padding: 6px 0;
    }
    .valid-readout { font-size: 12px; color: #dce4ee; text-align: center; margin: 2px 0; font-weight: 600; }

    .hour-grid {
      display: grid; grid-template-columns: repeat(7, 1fr); gap: 3px;
      max-height: 190px; overflow-y: auto; padding-right: 2px;
    }
    .hr-btn {
      background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
      border-radius: 3px; padding: 4px 0; font-size: 10.5px; font-weight: 600; cursor: pointer;
    }
    .hr-btn.active { background: var(--accent); border-color: var(--accent); color: #fff; }

    .acc-group { border: 1px solid var(--border); border-radius: 4px; overflow: hidden; margin-bottom: 6px; }
    .acc-head {
      background: #203b5a; color: #fff; padding: 7px 10px; font-size: 12px; font-weight: 700;
      cursor: pointer; display: flex; justify-content: space-between;
    }
    .acc-body { background: #181e26; display: flex; flex-direction: column; }
    .acc-body.closed { display: none; }
    .param-item {
      padding: 7px 10px; font-size: 12.5px; color: #8bc2ff; cursor: pointer;
      border-top: 1px solid #242c37; background: transparent; border-left: none; border-right: none; border-bottom: none; text-align: left;
    }
    .param-item:hover { background: #232d3b; }
    .param-item.active { background: #2b82d933; color: #fff; font-weight: 700; border-left: 3px solid var(--accent); }
    .param-item.disabled { color: #566270; opacity: 0.55; cursor: not-allowed; }
    .param-item.disabled:hover { background: transparent; }

    .stage { flex: 1; display: flex; flex-direction: column; background: var(--bg); overflow: hidden; }
    .map-wrap { flex: 1; display: flex; align-items: center; justify-content: center; padding: 10px; overflow: hidden; }
    .map-wrap img { max-width: 100%; max-height: 100%; border-radius: 6px; box-shadow: 0 6px 24px rgba(0,0,0,0.45); }
    .timeline {
      height: 46px; background: var(--panel); border-top: 1px solid var(--border);
      display: flex; align-items: center; gap: 10px; padding: 0 14px; flex-shrink: 0;
    }
    .timeline input[type="range"] { flex: 1; }

    .modal-bg {
      display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.72);
      z-index: 100; align-items: center; justify-content: center; padding: 16px;
    }
    .modal-bg.open { display: flex; }
    .modal {
      background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
      width: 100%; max-width: 560px; padding: 16px;
    }
    .modal h3 { margin: 0 0 12px 0; font-size: 14px; letter-spacing: 0.5px; color: var(--muted); text-transform: uppercase; }
    .model-cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
    .m-card {
      background: var(--panel-alt); border: 1px solid var(--border); border-radius: 6px;
      padding: 12px; cursor: pointer; text-align: left; color: var(--text);
    }
    .m-card:hover, .m-card.active { border-color: var(--accent); background
