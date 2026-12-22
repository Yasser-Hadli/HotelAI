# Exécuter le pilote sur Kaggle

**Archive historique du pilote initial.** V1 et V2 ont déjà été entraînés et importés ; ce notebook ne reconstitue pas la préparation V2 et ne doit pas être relancé pour finaliser la livraison. Pour l'utilisation actuelle, consulter [LIVRAISON_ADAM.md](LIVRAISON_ADAM.md) et [RAPPORT_YASSER.md](RAPPORT_YASSER.md).

1. Sur le PC, créer une archive ZIP contenant à sa racine `finetuning/`, `hotelai/`, `data/prepared/` (les trois JSONL et le manifeste) et `requirements-gpu.txt`. Ne pas inclure `.venv`, les données brutes ou les anciens outputs. Garder cette archive privée.
2. Dans Kaggle, créer un dataset **privé** depuis cette archive, sans le rendre public ; attendre son traitement. Créer un notebook, puis utiliser Add Input pour lui associer ce dataset privé. Selon l'interface, les fichiers peuvent être extraits sous `/kaggle/input/<nom>/` : le notebook cherche automatiquement l'unique dossier contenant `requirements-gpu.txt`, `finetuning/train.py` et `data/prepared/train.jsonl`. Si Kaggle a conservé seulement le ZIP, l'extraire dans un nouveau dataset ou adapter explicitement la cellule de localisation ; ne pas extraire dans `/kaggle/input`, qui est en lecture seule.
3. Importer `notebooks/train_kaggle.ipynb` dans le notebook Kaggle. Dans les paramètres de session, activer un accélérateur GPU NVIDIA et Internet (pour les paquets et Qwen). Exécuter les cellules dans l'ordre. La première vérifie `nvidia-smi`, puis l'installation des versions, la disponibilité CUDA et les fichiers. Si la session demande un redémarrage après installation, redémarrer et relancer les cellules.
4. L'entraînement écrit dans `/kaggle/working/hotelai/outputs`. Examiner `training_config.json`, les loss de `training_log.json` et les checkpoints. Tester d'autres réglages uniquement avec `--split validation`. La cellule test doit être lancée une fois les choix figés ; elle effectue 500 générations pour chacun des deux modèles et peut prendre du temps. En cas d'interruption, conserver les logs et relancer après diagnostic ; aucun résultat n'est garanti avant une exécution complète.
5. La dernière cellule crée `/kaggle/working/hotelai_results.zip`. Télécharger cette archive depuis les fichiers de sortie Kaggle ou la sortie de la session ; copier `outputs/adapter` localement et conserver `results.json`, configuration, journaux et checkpoints. La sauvegarde d'une session et le partage/publication sont des opérations distinctes : ne pas rendre le notebook, le dataset ou le modèle publics sans accord.

En cas de dépassement mémoire sur un GPU 8 Go, redémarrer la session pour libérer la mémoire, vérifier les autres processus et la longueur des exemples ; les réglages sont un point de départ et n'ont pas été validés sur ce GPU. Les installations dépendent aussi de l'image Kaggle et du pilote ; relever l'erreur exacte avant d'ajuster l'environnement. Pour évaluer après modification du pilote, figer les choix sur validation puis utiliser le test.

Pour préparer exactement l'archive sous PowerShell, depuis la racine du projet :

```powershell
New-Item -ItemType Directory -Path kaggle_bundle/data -Force | Out-Null
Copy-Item finetuning, hotelai -Destination kaggle_bundle -Recurse
Copy-Item data/prepared -Destination kaggle_bundle/data -Recurse
Copy-Item requirements-gpu.txt kaggle_bundle/
Compress-Archive -Path kaggle_bundle/* -DestinationPath hotelai_kaggle.zip
```

Si l'archive existe déjà, choisir un autre nom ou la supprimer après vérification. Le dossier temporaire peut contenir des `__pycache__` sans effet sur l'entraînement.
