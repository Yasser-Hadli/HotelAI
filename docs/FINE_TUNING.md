# Guide de fine-tuning

**État de la livraison :** deux entraînements consignés dans les journaux Kaggle ont été importés. V2 est l'adaptateur officiel `models/v2/adapter` ; V1 est conservé localement dans `models/v1/adapter` et n'est pas inclus dans Git. Aucun nouvel entraînement n'est nécessaire pour l'inférence. Les fichiers historiques ci-dessous décrivent le pilote et ne reproduisent pas à eux seuls la constitution des données V2 ou du test final.

V1 a utilisé `data/prepared`, 1 epoch et un batch effectif de 8 ; V2 a utilisé `data/balanced`, 2 epochs et un batch effectif de 8. Les deux configurations enregistrent un GPU Tesla T4, LoRA r=8, alpha=16, dropout=0,05, q_proj/v_proj et 540 672 paramètres entraînables. V2 a 1 500 exemples par classe, contre 2 156 / 844 dans le train initial. La validation n'a pas changé. Les fichiers montrent des répétitions et une sélection issue de train, mais le script exact de rééquilibrage et le mode de constitution de `data/final_test/test.jsonl` ne figurent pas dans l'archive ; ils ne sont pas entièrement reproductibles à partir des preuves fournies.

Les journaux et métriques importés sont dans `artifacts/v1` et `artifacts/v2`. Le test V1 utilise `data/prepared/test.jsonl`, tandis que le test final V2 utilise `data/final_test/test.jsonl` : ne pas comparer directement leurs scores comme s'ils portaient sur le même jeu. La comparaison base/V2 à l'intérieur du fichier de résultats final porte bien sur les mêmes 500 exemples selon le journal. Les chemins historiques `outputs` des JSON sont ceux de Kaggle ; V2 est sous `models/v2/adapter` et ses fichiers sont versionnés. L'adaptateur V1 et les checkpoints restent locaux et sont exclus de Git. `artifacts/sha256-share.json` contrôle les fichiers publiés ; `artifacts/sha256.json` conserve les empreintes complètes de l'archive originale et nécessite aussi les fichiers locaux exclus.

Installation et appel CPU : voir [LIVRAISON_ADAM.md](LIVRAISON_ADAM.md). Ne pas régler les hyperparamètres sur le test final.

Python 3.11 ; les dépendances minimales locales sont dans `requirements.txt`, celles du pilote dans `requirements-gpu.txt`. Créer un environnement séparé et installer ces dernières sur la machine NVIDIA ; les versions directes sont fixées mais les dépendances transitives ne sont pas verrouillées. La disponibilité de CUDA dépend du pilote et de la distribution PyTorch. Le pilote utilise FP16, r=8, alpha=16, dropout=0,05, q_proj/v_proj, batch 1, accumulation 8, 1 epoch, learning rate 0,0002, graine 42 ; ce sont des valeurs initiales, pas une garantie pour chaque GPU. Réduire l'accumulation ne réduit pas la mémoire d'une passe ; en cas d'OOM, vérifier la longueur et les autres processus. Ne jamais régler sur test.

```bash
python -m unittest discover -s tests -v
python -m finetuning.train --data-dir data/prepared --output outputs
python -m finetuning.evaluate --split validation --adapter outputs/adapter --output outputs/validation_results.json
# Une fois les choix figés :
python -m finetuning.evaluate --split test --adapter outputs/adapter --output outputs/results.json
```

Le modèle est téléchargé depuis Hugging Face ; l'accès réseau et les conditions du modèle s'appliquent. L'entraînement est volontairement bloqué sans CUDA. Le chat template crée le préfixe de génération puis la conversation complète ; les labels du préfixe et du padding sont -100, ceux de la réponse et du marqueur de fin restent supervisés. Un préfixe incompatible ou une séquence dépassant 512 tokens interrompt le traitement. L'entraînement n'ouvre jamais test. L'adaptateur seul nécessite toujours le modèle de base.

Le calcul classe 1 donne précision/rappel/F1, puis F1 macro sur les classes 0 et 1. Chaque génération non conforme est une erreur : accuracy sur tous les exemples, et faux négatif pour sa classe réelle. La matrice est 2 × 3 (lignes réelles 0/1, colonnes prédites 0/1/invalide). Les taux et métriques de majorité utilisent les mêmes exemples ; sa classe est déterminée sur train, égalité départagée par 0. Zéro dénominateur donne 0. Aucune métrique n'est inventée.

Pour récupérer le CSV : télécharger l'archive de [Hotel Booking Demand sur Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), après connexion et acceptation des conditions, extraire `hotel_bookings.csv` dans `data/raw/`. Attribution : Antonio, de Almeida et Nunes, *Hotel Booking Demand*, DOI 10.1016/j.dib.2018.11.126 ; licence CC BY 4.0 de la distribution Kaggle. Le CSV n'est pas requis pour le pipeline actuel. Attention : `python -m hotelai.prepare_data` écrit par défaut dans `data/prepared` et écraserait aussi test ; pour vérifier une régénération sans modifier les fichiers livrés, utiliser `python -m hotelai.prepare_data --out data/regenerated` puis comparer les fichiers et le manifeste.
