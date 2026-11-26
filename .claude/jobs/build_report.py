# Puts the data and the pictures into the report template (file assembly only, no computation).
import base64, glob, json, os
template = open("reports/multi_task_template.html").read()
images = {}
for path in sorted(glob.glob("reports/assets/*.jpg")):
    images[os.path.basename(path)[:-4]] = "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()
page = template.replace("/*DATA*/null", open("reports/assets/data.json").read()).replace("/*IMAGES*/null", json.dumps(images))
# The published page must be a fragment; the local file is a complete document.
open("reports/multi_task_page.html", "w").write(page)
head = '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>body{margin:0}[hidden]{display:none!important}</style></head><body>\n'
open("reports/multi_task_report.html", "w").write(head + page + "</body></html>\n")
print(len(page))
