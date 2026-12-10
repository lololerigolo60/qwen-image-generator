# -*- coding: utf-8 -*-
"""Point d'entrée du générateur d'images Qwen-Image 2.1.

Construit l'application (ui.Application) puis lance la boucle Tk.
Toute la logique d'interface est dans ui.py ; ce fichier reste minimal.
"""
from ui import Application


def main():
    app = Application()
    app.mainloop()


if __name__ == "__main__":
    main()
