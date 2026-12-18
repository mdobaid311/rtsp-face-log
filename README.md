# Face Log

Watches an RTSP camera, recognises faces, saves them on your computer and keeps a
log of who came in and when. Everything stays on your PC: no cloud, no account.

- Reads any RTSP camera or NVR (Hikvision, Dahua/CP Plus, Tapo, Reolink, ...), a webcam, or a video file.
- Recognises the people you add as photos in `known_faces/<Name>/`.
- Logs each arrival to `data/entries.csv` with the name, date, time and a face snapshot.
- Someone standing in view is logged once; they're logged again only after being out of view for the cooldown (5 minutes by default).
- Strangers get an id like `unknown-0003` and keep it on later visits. Name them later with one command and their past log entries update too.
- Reconnects on its own if the camera drops.

Face detection and recognition use OpenCV's built-in YuNet and SFace models, so there's
**no dlib, CMake or Visual Studio build tools to install** on Windows.

## Setup on Windows

1. Install **Python 3.11 or newer** from [python.org](https://www.python.org/downloads/) (tick "Add python.exe to PATH").
2. Download or clone this folder, then double-click **`setup.bat`**. It creates a virtual
   environment, installs OpenCV, downloads the two face models (about 40 MB) and makes `config.toml`.
3. Open **`config.toml`** and set your camera's RTSP address under `[camera]`.
4. Add people: make a folder per person in `known_faces\` and put 2 to 5 clear, front-facing photos in each.

   ```
   known_faces\
     Mohammed\  1.jpg  2.jpg
     Ayesha\    photo.png
   ```

5. Check the camera works:

   ```
   start.bat check
   ```

   It prints the frame size and how many faces it found, and saves the frame to `data\check_frame.jpg`.

6. Start watching: double-click **`start.bat`**. A window shows the live video with names on the faces.
   Press **Q** in the window or **Ctrl+C** in the console to stop.

### Doing it by hand instead of the .bat files

```
py -3 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python download_models.py
copy config.example.toml config.toml
python main.py check
python main.py run
```

## Keeping the camera password out of files

Any of these works:

- Put it straight in `config.toml` (this file is git-ignored, so it never goes to GitHub).
- Use a variable in the address: `source = "rtsp://admin:${CAM_PASSWORD}@192.168.1.64:554/..."`, then run `setx CAM_PASSWORD yourpassword` once in a console.
- Set the whole address: `setx FACELOG_RTSP_URL "rtsp://admin:pass@192.168.1.64:554/..."`.

The app always prints the address with the password hidden.

## What gets saved

```
data\
  entries.csv                       the entry log
  snapshots\2026-12-18\
    20261218_091502_Mohammed_face.jpg    face crop for that entry
    20261218_091502_Mohammed_frame.jpg   whole frame with a box (optional)
  unknown\unknown-0003\             face crops + embeddings of a stranger
  known_cache.json                  cached face data from known_faces\
```

`entries.csv` opens in Excel. Columns:

| timestamp | date | time | name | person_id | similarity | camera | face_snapshot | frame_snapshot |
|---|---|---|---|---|---|---|---|---|
| 2026-12-18T09:15:02 | 2026-12-18 | 09:15:02 | Mohammed | Mohammed | 0.712 | front-door | snapshots\... | snapshots\... |
| 2026-12-18T09:21:40 | 2026-12-18 | 09:21:40 | Unknown | unknown-0003 | | front-door | snapshots\... | snapshots\... |

If you have the CSV open in Excel while the app runs, Excel locks it. The app holds new
entries in memory and writes them as soon as the file is closed.

## Naming an unknown visitor

```
start.bat unknowns
start.bat name unknown-0003 "Ali"
```

`unknowns` lists each stranger with their visit count and photo folder. `name` moves their
face crops into `known_faces\Ali\`, changes their past log rows to "Ali" (the
`person_id` column keeps `unknown-0003` so you can trace it), and a running app picks up
the change within about 10 seconds.

You can also just drop new photos into `known_faces\`; the running app reloads them.

## Settings (config.toml)

| Setting | Default | What it does |
|---|---|---|
| `camera.source` | | RTSP URL, a webcam number like `"0"`, or a video file path |
| `camera.name` | `camera` | Written in each log row |
| `camera.process_every_n_frames` | 3 | Recognise on every Nth frame. Raise it if the CPU is busy |
| `recognition.match_threshold` | 0.40 | How close a face must be to count as a match (0 to 1). Raise it if people get mixed up, lower it if known people show as unknown |
| `recognition.min_face_size` | 60 | Ignore faces smaller than this (pixels) |
| `recognition.confirm_frames` | 2 | A face must be seen this many times in a row before it's logged |
| `logging.cooldown_seconds` | 300 | Time out of view before someone is logged again |
| `logging.save_full_frame` | true | Also save the full frame for each entry |
| `display.show_window` | true | Show the live video window (`run --no-window` also turns it off) |

## Tips

- **CPU use:** most cameras offer a smaller sub-stream (Hikvision `.../Channels/102`, Dahua `subtype=1`). Use it if faces are still big enough, or raise `process_every_n_frames`.
- **Placement:** faces should be at least about 80 pixels wide in the picture and lit from the front. A door camera at head height works far better than one on the ceiling.
- **Find your RTSP address:** check the camera's manual or app, or test it in VLC (Media > Open Network Stream) first.
- **Run at startup:** add `start.bat` to Task Scheduler with "At log on", or put a shortcut to it in `shell:startup`.
- **Privacy:** this records people's faces. Let people know a camera is in use where they enter, and follow the rules that apply where you are.

## Tests

The tests run the whole pipeline (video reading, enrolment, matching, cooldown, unknown ids,
snapshots, the CSV log and naming) on a generated video, with a stand-in face engine so they
don't need the models or a camera:

```
python -m unittest discover -s tests -v
```

## Project layout

```
main.py               command line: run, check, enroll, unknowns, name
facelog\config.py     reads config.toml
facelog\camera.py     RTSP/webcam/file reader with auto-reconnect
facelog\engine.py     YuNet face detection + SFace recognition (OpenCV)
facelog\gallery.py    known people and unknown visitors
facelog\recorder.py   entry log, cooldown and snapshots
facelog\app.py        the watch loop and live window
download_models.py    fetches the two ONNX models from the OpenCV model zoo
setup.bat / start.bat Windows helpers
```

Models: [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and
[SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) from the OpenCV model zoo. Each model page lists its license.
# rtsp-face-log
