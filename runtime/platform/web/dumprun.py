#!/usr/bin/env python3
"""RECOMP_RUNNER for make_page.py: writes the game's argv, cwd and RECOMP_* environment to $WEB_RUN_JSON and exits"""
import json, os, sys
json.dump({"argv": sys.argv[1:], "cwd": os.getcwd(), "env": {k: v for k, v in os.environ.items() if k.startswith("RECOMP_")}},
          open(os.environ["WEB_RUN_JSON"], "w"), indent=1)
