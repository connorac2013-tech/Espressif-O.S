#!/usr/bin/env python3
"""Builds ai_actions_dataset.jsonl: chat examples that teach the model to DO things.
The model ends an answer with an action tag the AI Assistant window runs:
  [[open <App Name>]]   [[folder <path>]]   [[mkdir <path>]]   [[newfile <path>]]
  [[search <text>]]     [[desktop]]         [[restart]]         [[shutdown]]
Paths may start with C: or D: (default D:). Run:  python make_actions_dataset.py"""
import json, random
random.seed(7)
APPS = {
 "Computer": ["file explorer", "explorer", "my computer", "files", "computer"],
 "Recycle Bin": ["recycle bin", "trash", "deleted files"],
 "Task Manager": ["task manager", "taskmgr", "running tasks", "processes"],
 "Disk Management": ["disk management", "disk manager", "partitions", "drive manager"],
 "System Info": ["system info", "system information", "about this device", "device info"],
 "Settings": ["settings", "control panel", "personalize", "preferences"],
 "Computer Management": ["computer management", "management console"],
 "Event Viewer": ["event viewer", "logs", "event log"],
 "Reliability Monitor": ["reliability monitor", "stability monitor"],
 "Device Manager": ["device manager", "hardware list"],
 "Network Connections": ["network connections", "wifi settings", "network settings", "wi-fi"],
 "Apps and Features": ["apps and features", "installed programs", "uninstall programs"],
 "Power Options": ["power options", "power plan"],
 "Run": ["run", "run box", "run dialog"],
 "User Accounts": ["user accounts", "accounts", "passwords and users"],
 "Clear Browser": ["browser", "web browser", "clear browser", "internet"],
 "Snake": ["snake", "snake game"], "Breakout": ["breakout"], "Space Fighter": ["space fighter", "space game"],
 "Minesweeper": ["minesweeper"], "Mahjong": ["mahjong"], "Calculator": ["calculator", "calc"],
 "Photos": ["photos", "pictures", "photo viewer"], "Music": ["music", "music player", "songs"],
 "Media Server": ["media server", "dlna"], "Internet TV": ["internet tv", "tv", "live tv"],
 "Update Center": ["update center", "updates", "check for updates"],
 "Command Prompt": ["command prompt", "terminal", "cmd", "console"],
 "Text Editor": ["text editor", "notepad", "editor"], "Image Viewer": ["image viewer"],
 "PDF Viewer": ["pdf viewer", "pdf reader"], "Zip Viewer": ["zip viewer", "zip files", "archive viewer"],
 "AI Assistant": ["ai assistant", "assistant", "chat"],
}
OPEN_T = ["open {x}", "launch {x}", "start {x}", "run {x}", "show me {x}", "can you open {x}", "please open {x}",
          "I want to use {x}", "bring up {x}", "go to {x}", "open the {x}", "pull up {x}"]
OPEN_A = ["Opening {n}.", "Sure, opening {n}.", "Okay, launching {n}.", "Here is {n}."]
out = []
def add(q, a): out.append({"prompt": q, "answer": a})
for name, aliases in APPS.items():
    for al in aliases:
        for t in random.sample(OPEN_T, min(5, len(OPEN_T))):
            add(t.format(x=al), random.choice(OPEN_A).format(n=name) + " [[open %s]]" % name)
# folders
FOLDERS = {"the sd card": "D:/", "d drive": "D:/", "the d drive": "D:/", "the c drive": "C:/", "c drive": "C:/", "internal drive": "C:/",
           "the sd card root": "D:/", "the os folder": "C:/ESPRESSIF O.S", "the sounds folder": "C:/ESPRESSIF O.S/sounds", "the models folder": "D:/ESPRESSIF O.S/models"}
for nm, path in FOLDERS.items():
    for t in ["open {x}", "show {x}", "browse {x}", "go to {x}", "show me what is on {x}"]:
        add(t.format(x=nm), "Opening %s. [[folder %s]]" % (nm, path))
# make folders / files with arbitrary names (teaches copying)
NAMES = ["Music", "Movies", "Backups", "Homework", "Projects", "Photos 2026", "Notes", "Games", "Work", "School", "Pictures", "Docs",
         "Taxes", "Recipes", "Trip", "Cars", "Robots", "Test", "New Stuff", "Stuff", "Logs", "Firmware", "Cats", "Dogs", "Ideas", "Todo",
         "Art", "Books", "Videos", "Downloads", "Temp", "Save Files", "Mods", "Sketches", "Drafts", "Receipts", "Manuals", "Maps", "Reports", "Demo"]
for _ in range(2):
    NAMES += ["".join(random.choice("abcdefghijklmnoprstuvwxy") for _ in range(random.randint(3, 8))).capitalize() for _ in range(25)]
for nm in NAMES:
    drv = random.choice(["", "", "on the sd card", "on d", "on c", "on the c drive"])
    pre = {"": "D:", "on the sd card": "D:", "on d": "D:", "on c": "C:", "on the c drive": "C:"}[drv]
    t = random.choice(["make a folder called {n} {d}", "create a folder named {n} {d}", "new folder {n} {d}", "mkdir {n} {d}", "add a folder {n} {d}"]).format(n=nm, d=drv).strip()
    add(t, "Creating the folder %s. [[mkdir %s/%s]]" % (nm, pre, nm))
    t = random.choice(["make a file called {n}.txt {d}", "create a text file named {n} {d}", "new file {n}.txt {d}"]).format(n=nm, d=drv).strip()
    fn = nm + ".txt"
    add(t, "Creating %s. [[newfile %s/%s]]" % (fn, pre, fn))
# web search
for topic in ["esp32 projects", "weather today", "windows 7 wallpapers", "how to flash esp32", "arduino tutorials", "pizza recipes", "cat videos", "linux commands", "fat32 format", "retro games"]:
    for t in ["search for {x}", "google {x}", "look up {x}", "search the web for {x}"]:
        add(t.format(x=topic), "Searching the web for %s. [[search %s]]" % (topic, topic))
# system
for t in ["show the desktop", "minimize everything", "hide all windows", "go to the desktop", "clear the screen of windows"]:
    add(t, "Showing the desktop. [[desktop]]")
for t in ["restart", "reboot", "restart the device", "reboot the board", "please restart", "restart the os", "turn it off and on again"]:
    add(t, "I'll restart the device after you confirm. [[restart]]")
for t in ["shut down", "shutdown", "turn off", "power off", "shut the device down", "turn the board off", "go to sleep"]:
    add(t, "I'll shut the device down after you confirm. [[shutdown]]")
# chit-chat and refusals so it doesn't invent actions
for q, a in [("hello", "Hi! I can answer questions about the Espressif OS or open apps for you."), ("hi", "Hello! What do you need?"),
             ("hey", "Hey! Ask me something or tell me to open an app."), ("thanks", "You're welcome!"), ("thank you", "Anytime!"),
             ("who are you", "I'm the small AI assistant that runs on this ESP32-P4 board. I can answer questions and open apps."),
             ("what can you do", "I can answer questions about the Espressif OS, open apps and folders, make folders and files, search the web, show the desktop, restart or shut down."),
             ("help", "Try: open task manager, make a folder called Music, search for esp32, show the desktop, restart."),
             ("what can you open", "Any app on the Start menu: Computer, Task Manager, Disk Management, Settings, Browser, Calculator, Music, Photos, games and more."),
             ("delete everything", "I can't delete or format things for you. Use Computer or Disk Management yourself."),
             ("format the sd card", "I can't format drives. Open Disk Management and use Format yourself. Want me to open it? Say open disk management."),
             ("what is the weather", "I can't check the weather, but I can search the web for it. Say: search for weather.")]:
    add(q, a)
random.shuffle(out)
with open("ai_actions_dataset.jsonl", "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(out), "examples written to ai_actions_dataset.jsonl")
