import sys
with open("data_preview.json", "r", encoding="utf-8") as f:
    data = f.read()
with open("dashboard.html", "r", encoding="utf-8") as f:
    html = f.read()

prefix = '<script id="app-data" type="application/json">'
suffix = '</script>'
start = html.find(prefix)
if start != -1:
    start += len(prefix)
    end = html.find(suffix, start)
    new_html = html[:start] + data + html[end:]
    with open("dashboard.html", "w", encoding="utf-8") as f:
        f.write(new_html)
else:
    print("Prefix not found")
