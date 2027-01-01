**Deutsch** · [English](README.en.md)

# Hirntumoren in MRT-Bildern segmentieren

In diesem Freizeitprojekt wollte ich herausfinden, wie genau ein U-Net einen Hirntumor auf einem MRT-Bild abgrenzen kann. Dafür habe ich in PyTorch ein eigenes U-Net entwickelt und trainiert. Als Vergleich diente mir ein zweites U-Net mit einem auf ImageNet vortrainierten ResNet-34-Encoder.

[Zum Jupyter Notebook](brain_tumor_segmentation.ipynb)

**Demo im Browser ausprobieren.** Lade das Projekt herunter, entpacke es und öffne [docs/mask-demo-de.html](docs/mask-demo-de.html). Die Demo läuft ohne Python, GPU und Datensatz.

## Warum Dice und IoU?

Im rechten Beispiel verfehlt die Vorhersage die markierte Fläche komplett. Trotzdem sind **84,6 % der Pixel** richtig zugeordnet, weil der Hintergrund so viel Platz einnimmt. Dice und IoU messen die Überlappung der beiden Flächen. Hier liegen beide Werte bei null.

![Drei künstliche Masken im Vergleich. Die Vorhersage trifft die Fläche fast genau, markiert zu viel oder verfehlt sie ganz.](docs/masken.png)

Die Masken für die Demo habe ich aus geometrischen Formen erstellt. Die Originalaufnahmen zeige ich hier nicht, da ich keine Freigabe zur Veröffentlichung bestätigen konnte.

## Wie haben die Modelle abgeschnitten?

Von den 801 MRT-Bildern aus [Br35H von Ahmed Hamada](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) habe ich 645 fürs Training und jeweils 78 für die Validierung und den Test verwendet.

| Modell | Dice | IoU |
| --- | ---: | ---: |
| Eigenes U-Net | 0,8799 | 0,8176 |
| U-Net mit ResNet-34 | **0,8995** | **0,8380** |

Im Notebook habe ich zuerst 24 Testbilder ausgewertet. Für die Tabelle habe ich Dice und IoU über alle 78 Testbilder gemittelt. Der Schwellenwert lag bei 0,5.

![Dice auf den Validierungsdaten. Das eigene U-Net erreichte 0,9163 in Epoche 21, das U-Net mit ResNet-34 erreichte 0,9229 in Epoche 11.](docs/Validierung.svg)

[Trainingskurven für Loss und Dice ansehen](reports/plots/unet_vs_smp.png)

## Was mir beim Auswerten aufgefallen ist

Mein Code hatte kreisförmige Markierungen übersprungen. Dadurch blieben drei Trainingsmasken und eine Testmaske leer. Für den Vergleich habe ich die Testmaske aus den Markierungen neu erstellt und beide Modelle ohne erneutes Training ausgewertet.

<details>
<summary>Modelle selbst trainieren</summary>

Ich habe das Training unter Windows 64 Bit mit Python 3.13.18, PyTorch 2.11 und einer RTX 3080 getestet.

Für diese Anleitung brauchst du [Conda](https://docs.conda.io/projects/conda/en/stable/commands/create.html), eine mit [PyTorch und CUDA 12.8](https://pytorch.org/get-started/previous-versions/) kompatible NVIDIA-GPU und einen passenden Treiber. Auf einem Mac oder einem Rechner ohne CUDA läuft der Trainingscode so nicht.

Der Datensatz ist separat erhältlich. Prüfe, ob du ihn für deinen Zweck verwenden darfst. Lege den Ordner `Br35H-Mask-RCNN` unter `brain_tumor_dataset/` ab.

Öffne den Anaconda Prompt im Projektordner. Die erste Zeile erstellt die Umgebung. Falls du `ComputerVision` bereits für dieses Projekt eingerichtet hast, reicht zum Aktivieren die zweite Zeile.

```shell
conda create -n ComputerVision python=3.13 pip
conda activate ComputerVision
python -m pip install -r requirements-gpu.txt
python -m ipykernel install --user --name computervision --display-name "ComputerVision (Python 3.13, CUDA)"
```

Die letzte Zeile registriert den Kernel für Jupyter. Öffne das Notebook in [JupyterLab](https://jupyter.org/install) oder [VS Code mit der Jupyter-Erweiterung](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) und wähle **ComputerVision (Python 3.13, CUDA)** aus. Die Importzelle zeigt den Namen der GPU an. Ohne CUDA stoppt das Training.

</details>

Die [MIT-Lizenz](LICENSE) gilt für meinen Code. Die Rechte an den Bildern liegen bei den jeweiligen Rechteinhabern.
