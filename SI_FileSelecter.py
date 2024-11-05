# -*- coding: utf-8 -*-
"""
Created on Tue Oct 29 23:55:21 2024

@author: jbren
"""

import tkinter as tk
from tkinter import filedialog
import SI_initialize
init=SI_initialize.init()

def select_directory(initial_dir=init.image_dir):
    """
    Creates a directory selection dialog with specified starting directory.
    
    Args:
        initial_dir (str): Starting directory path (default: None)
    
    Returns:
        str: Selected directory path or None if cancelled
    """
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    
    directory = filedialog.askdirectory(
        title="Select Directory",
        initialdir=initial_dir if initial_dir else "/"
    )
    
    return directory if directory else None