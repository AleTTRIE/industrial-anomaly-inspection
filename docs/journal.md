# Séance 1 : 15 et 16 Octobre
- pourquoi du non supervisé plutôt qu'un classifieur ;
Parce ce que dans ce projet, les défauts sont beaucoup moins présent que les bons exemples. De plus, il existe plusieurs types/formes de défauts dont certains que l'on ne connait potentiellement pas encore donc nous n'allons nécessairement pas avoir assez d'exemple pour faire un entrainement supervisé tel que pour un classifieur. Un classifieur a besoin d'avoir vu un défaut (plusieurs fois) pour pouvoir le reconnaitre. Alors qu'avec le non supervisé, on lui apprend ce qui est normal, ce qui sera donc "pas normal" sera éloigné et identifiable.

- PatchCore en 3 lignes : mémoire de patchs, une seule époque, score par le max ;
Pour récupérer les informations d'une image, nous allons le passer dans un CNN où les couches sont gelés, on ne prend pas toutes les couches, car on ne veut pas classifier mais extraire l'information. Du au faite que ce soit gelé, le résultat est déterministe pour une image (Pas besoin de le faire plusieurs fois par image). Vu que l'on extrait le résultat sur une couche intermédiare, on obtient une grille de vecteur en 32x32 donc 1024 vecteurs, appelé ici patch. Tous ces vecteurs sont gardés en mémoire pour savoir à quoi ressemble une pièce normal. On préfère ne pas tout garder car la recherche du plus proche voisin est lente et lourde en mémoire donc on garde environ 10% tout en essayant de garder une diversité. 
Pour savoir si une image test est normal ou pas, nous extrayons de la meme facon les patchs puis pour chacun d'entre eux, on regarde le patch en mémoire qui est le plus proche avec celui ci. On calcul ensuite la distance entre ces deux patchs, distance faible -> ressemble à quelque chose que l'on connait, distance forte -> jamais vu donc suspect. Pour l'image test, nous prenons la distance maximum parmi les patchs testés.
Info sup -> la carte d'anomalie : la grille des distances localise le défaut, et c'est elle qui sert à l'AUROC pixel

- pourquoi l'AUROC ne suffit pas pour la production ;
Le modèle utilisé donne un score pour chaque image, et pour chaque seuil possible, on regarde deux valeurs : le rappel (part des défauts détectés) et le taux de faux rejets (bonnes pièces vu comme défectueuses). La coube ROC compare ces deux valeurs pour chaque seuil et AUROC nous donne l'aire sous cette courbe. Elle se lit simplement : c'est la probabilité qu'une image défectueuse tirée au hasard ait un score plus élevé qu'une image bonne tirée au hasard. 0,5 correspond au hasard, 1 à un classement parfait.
Mais elle ne nous dit pas quel seuil choisir en production (car elle résume tous les seuils).
Un AUROC de 0.99 peut paraitre un super bon résultat mais il ne prend pas en compte le déséquilibre du problème. (Ex: 100k pièces, 0.1% défectueux, si on rejette simplement 2%, ça fait environ 2k pièces bonnes, ce qui est énorme, même si les 100 pièces défectueuses sont dans ces 2%).
Il ne prend pas en compte la différence d'impacte entre les erreurs. Une mauvaise pièce jugée bonne est envoyé chez le client, alors qu'une bonne pièce jugé défectueuse qui est vérifié manuelle est moins couteux. 


- le piège de l'accuracy : le modèle « toujours OK » obtient 99,9 % ;
Quand une classe est très rare, l'accuracy est dominée par la classe majoritaire. Elle peut être excellente pour un modèle qui ne détecte rien. On regarde plutot : le rappel, le taux de faux rejets ou la précision.

- LF / CRLF
La fin de ligne est un caractère invisible : LF (\n) sous Linux et macOS, CRLF (\r\n) sous Windows.
Ton code tourne au final sous Linux : dans l'image Docker, dans la CI et sur Cloud Run. Un script shell en CRLF y plante, avec une erreur du genre /bin/sh^M: bad interpreter, où le ^M est le \r en trop. Tu ne le vois pas dans l'éditeur, donc tu peux chercher longtemps.
La solution : .gitattributes avec * text=auto eol=lf. La règle est écrite dans le repo, donc elle s'applique à tout le monde, au lieu de dépendre de la configuration Git de chaque machine.





# Séance 2 : 20 au 22 octobre 2026, premier entraînement

## Mise en route
- Lire une trace d'erreur :
  (Par où commencer ? Comment repérer si l'erreur vient de mon code ou d'une librairie ?)
  Méthode, sur l'exemple du 404 :
  1. Lire la dernière ligne : type et message de l'erreur.
     `urllib.error.HTTPError: HTTP Error 404: Not Found` = le serveur répond que l'URL n'existe pas.
  2. Repérer à qui appartient chaque ligne grâce au chemin :
     `notebooks\` = mon code, `.venv\...\site-packages\` = librairies, `Python311\Lib\` = Python standard.
  3. Remonter jusqu'à la dernière ligne de mon code : c'est l'appel qui a mené à l'erreur, pas forcément le coupable.
     Ici `first_run.py`, line 19 : `engine.fit(...)`, appel correct.
  4. Lire les noms de fonctions entre les deux pour avoir l'histoire :
     `fit` → `prepare_data` → `download_and_extract` → `urlretrieve` → 404.
     Conclusion : anomalib essaie de télécharger MVTec via un lien mort codé en dur. Le problème ne vient pas de mon code.

  Deuxième exemple, le `MemoryError` : la trace commence par `multiprocessing\spawn.py` puis `first_run.py, line 1` (un import).
  C'est un worker lancé par spawn qui réimporte mon script : signe que le problème vient des workers.

- Le lien de téléchargement mort :
  (Pourquoi une URL écrite en dur finit par casser ? Comment j'ai contourné ?)
  L'URL pointait vers un hébergeur de fichiers. MVTec a refait son site et changé d'hébergement, donc l'ancien lien est mort ;
  "anomalib 2.7.0" a été publiée avec ce lien figé dans le code. La librairie ne peut pas suivre les changements d'un site externe.
  J'ai donc cherché un autre lien ou un lien vers une copie puis je l'ai download pour ne plus dépendre de lien externe.
  Car le prepare_data regarde en premier ce qu'il y a sur le disque avant d'aller télécharger le dataset.

- Les workers sous Windows :
  (Pourquoi 8 workers ont fait planter la RAM ? Pourquoi num_workers=0 est le bon choix ici ? Dans quel cas j'en remettrais ?)
  Un worker sous Windows est assez couteux car il lance un Python neuf et vide par workers, qui doivent chacun réexecuter pour rattraper le processus principal, ça implique également les importations qui sont TRES lourd. Ce qui explique pourquoi ça plante.
  La raison du "num_workers=0" est donc juste au dessus, au lieu de lancer un worker lent au démarage et lourd, j'utilise juste le processus principal mais c'est donc le GPU qui attend le CPU.
  Je mettrais plus de workers uniquement si il nous avons énormement de données, des gros traitement CPU ou pas mal d'époques pour l'entrainement.

## Calculs
- Patchs par image :
  (Image 256x256, layer2 divise par 8 → grille de ? x ? = ? patchs. Corrige ton 28x28 de la séance 1.)
  256x256 - "/8" -> 32x32 = 1024 patchs

- Taille de la banque mémoire :
  (209 images x ? patchs = ? vecteurs. 10 % de ça doit donner le 21 400 du log.)
  (? vecteurs x 1536 valeurs x 4 octets = ? Go. Comparé à la montée observée dans nvidia-smi ?)
  209 images x 1024 patchs = 214 016 vecteurs
  214 016 x 10% ~= 21 400 vecteurs gardés pour coreset
  214 016 vecteurs x 1 536 valeurs x 4 octets = 1 314 914 304 o ~= 1.3 Go (Se rapproche des +1Go vu dans nvidia-smi)
  Donc coreset est à 0.13 Go

## Ce que montre nvidia-smi
  (Pourquoi le GPU est à ~5 % pendant l'extraction ? Quelle phase le met à 95 % ?)
  Pendant l'extraction, le GPU est seulement à 5% car c'est la periode où l'on utilise le CPU, on crée les batchs en faisant les traitements nécessaires pour ensuite les envoyer au GPU. Dans le cas actuel, seul un processus principal tourne avec num_workers=0. Le GPU passe donc son temps à attendre le CPU.
  Pendant cette même extraction, la mémoire monte par paliers. La raison est que c'est la banque mémoire qui se remplit des vecteurs extraits des différentes images, et vu que ça se passe par batch, ça se fait par palier. Pendant cette phase, la banque mémoire est situé dans la VRAM (mémoire GPU). 
  Le but est de créer un coreset qui représente au mieux ce qui est valide/correct donc il nous faut un sous ensemble de patchs qui sont le plus représentatif de l'ensemble des patchs sinon nous aurons des faux rejet. Pour pouvoir valider un patch potentiel, il faut savoir si il est déjà bien représenté ou non, il faut donc le comparer avec les patchs choisis dans le coreset en construction, si sa distance minimum parmi les patchs choisis est basse, c'est qu'il est déjà bien représenté. Pour éviter de refaire les calculs de distances avec un coreset qui ne cesse de grandir, l'algorithme met à jour la distance minimale avec le nouveau patch choisi, on ne refait donc pas toutes la matrice des distances [dist_min = min(ancienne dist_min, distance au nouveau patch)] . L'algorithme doit donc regarder tous les patchs potentiels et pour chacun d'entre eux, il doit regarder la distance minimale parmi les patchs choisis ensuite il sélectionne le patch potentiel avec la plus grande distance minimale et l'ajoute au coreset. C'est donc assez long et couteux. Parlons chiffre : si nous devons garder 10% du total, ça fait 21.4k patchs à choisir donc 21.4k itérations aussi; dans chacune des itérations, nous devons actualiser la distance minimale envers le coreset avec le nouveau patch, donc 214k calculs de distance; soit 21.4k itérations de 214k comparaisons soit plus de 4.5 milliard de comparaisons. 
  Pendant la phase de coreset, vu que la banque mémoire est complète et en mémoire dans le GPU, les CPU ne sont plus utilisés. Le GPU tourne à 95%, car il effectue les 214k comparaisons à chaque itération.

## Le coreset coûte cher, et quadratiquement
  (bottle ~60 s, screw ~150 s alors qu'il n'y a que 1,5x plus d'images. Pourquoi ? Que se passe-t-il si je double les données ?)
  La formule f du nombre de comparaison en fonction de N, le nombre de patchs, est f(N) = r x N^2 (r est le ratio du coreset). 
  Partons du plus simple, si il y a 2x plus d'images, est ce qu'il y a 2x de comparaisons ? 
  Regardons : f(2N) = r x (2N)^2 = r x 4N^2 = 4 x r x N^2; Ca ne double pas, ça quadruple, l'évolution est donc quadratique, càd 10x plus d'images implique que ce sera 100x plus lent.
  Regardons bottle vs screw : 
  - 320 (img) x 1024 (patchs/img) = 327 680 patchs
  - 327k / 214k ~= 1.53, il y a donc environ 1.53x plus de patchs pour screw
  - 1.53^2 ~= 2.34, il y a donc environ 2.34x plus de comparaison pour screw
  - 60 x 2.34 = 140.4, ce qui se rapproche de 150s (Il manque de petit détail comme le fait que ce n'est pas parfaitement N^2 ou que l'on a calculé la durée lues à vue d'oeil mais l'ordre de grandeur est là)
  Et si le ratio du coreset passe de 10 % à 1 %, avec le même N ? Si on regarde la formule, on passerai de f(N)=0.1N^2 à f(N)=0.01N^2, on divise par 10 mais je rappelle que l'on perd en diversité, et le risque de faux rejet augmente fortement.

## Résultats bottle vs screw
| | bottle | screw |
|---|---|---|
| image_AUROC | 1.000 | 0.970 |
| image_F1 | 0.992 | 0.950 |
| pixel_AUROC | 0.986 | 0.989 |
| pixel_F1 | 0.727 | 0.369 |

- Pourquoi screw est plus dur :
  (Regarde train/good : qu'est-ce qui varie d'une vis à l'autre ? Taille des défauts ?)
  Les vis sont un problème plus difficile pour plusieurs raisons dans ce cas, elles ne sont pas tout le temps dans la meme position et les erreurs/défauts ne semble pas être de la meme taille et sont plus difficile à repérer que pour bottle. La taille des défauts est un problème car on passe à une carte de features/anomalie en 32x32 où chaque case représente 8x8 pixels, on perd donc logiquement de l'information dans cette moyenne de 64 pixels. Pourquoi la position variable gêne-t-elle ? Car une vis qui change meme un peu d'angle ne donne pas les mêmes patchs et donc ne se retrouvera pas forcement dans train/good et créera un faux rejet.

- AUROC pixel haute mais F1 pixel bas :
  (Quel lien avec le piège de l'accuracy de la séance 1 ?)
  Prenons un exemple : Une image de vis fait 256 × 256 = 65 536 pixels. Le défaut est une petite rayure de 20 × 20 = 400 pixels. La carte d'anomalie fait 32 × 32 et chaque case couvre 8 × 8 pixels. Une fois agrandie, elle est floue : la tache rouge déborde du défaut. Disons que le modèle marque une zone de 40 × 40 = 1 600 pixels, qui contient tout le défaut.
  - Rappel : quelle part des 400 pixels défectueux est détectée ?
    > R=400/400=1
  - Précision : parmi les 1 600 pixels marqués, combien sont vraiment défectueux ?
    > P=400/1600=.25
  - F1 = 2 × P × R / (P + R).
    > F1=(2x1x.25)/(1+.25)=.5/1.25=.4
  - Taux de faux positifs : 1 200 pixels bons marqués, sur combien de pixels bons au total ?
    > 1 200 / (65 536 − 400) = 1 200 / 65 136 ≈ 1,8 %
  On peut voir que le F1 à .369 de screw correspond à peu près au F1 calculé avec l'exemple et permet de nous donner une idée d'où vient le problème.
  Nous pouvons aussi comprendre pourquoi nous avons un aussi gros score pour AUROC, cela s'explique par le fait que le taux de pixel FP est minime et donc impacte peu l'AUROC.
  Ce qui nous permet de remettre à nouveau en question le 99.9% de la séance 1 où nous avions une valeur qui manquait d'informations et masqué la pertinence du système. Nous pouvons le voir ici avec la précision et l'AUROC, où 1200 erreurs de pixels pèsent 75% pour l'un et 1.8% pour l'autre. Ca dépend de quel point de vue on regarde, car l'on peut facilement noyer l'information comme on le voit juste avant avec l'AUROC qui divise les erreurs par tous les pixels bons (65 000, surtout du fond facile), alors que le F1 ne regarde que les pixels marqués et les vrais défauts.

- AUROC image = 1.0 mais F1 < 1 sur bottle :
  (Qu'est-ce que ça dit sur la différence entre "séparable" et "bien seuillé" ?)
  Reprenons un exemple : Le test bottle compte 63 défectueuses et 20 bonnes (chiffre de bottle). Suppose une seule bonne bouteille rejetée à tort.
  P=63/(63+1)=.9843, R=63/(63+0)=1, F1=2x1x.9843/(1+.9843)~=.992
  On retrouve le résultat obtenu par bottle.
  Différence entre "séparable" et "bien seuillé" :
  - Séparable, ce traduit par le fait que l'on peut différencier des groupes car ils ne s'entremele pas (AUROC=1) ou peu (AUROC<1) dans un espace (à une ou plusieurs dimensions).
  - Bien seuillé serait plus les lignes, droites, bordures qui sépare les différents groupes, donc bien le placer permettrer d'avoir des groupes plus ou moins pure, la pureté des groupes dépendrait du seuil utilisé.  Ici, en 1D, la frontière est un point : la valeur du seuil.
  Ex:
  score :  0.1  0.2  0.3  0.4  |  0.6  0.7  0.9
           bonnes              |  défectueuses
    - Avec un seuil à 0,5, il n'y a aucune erreur.
    - Avec un seuil à 0,35, la bonne à 0,4 est rejetée. Une bonne est rejetée, c'est le même type d'erreur que sur bottle.
    - Dans les deux cas, l'AUROC vaut 1,0 : le classement n'a pas changé.
  Laquelle des deux propriétés compte au final pour la production?
  > Ce serait le seuillage, car c'est lui qui permet de dire en fonction du score si une pièce est défectueuse ou non. Mais si il n'y avait pas de séparabilité, nous ne pourrions pas trouver de bon seuil qui permettrait de séparer les bonnes pièces des mauvaises. C'est notre model qui permet de les séparer mais c'est à nous de décider du seuil en fonction des coûts associés.

## Pièges à corriger plus tard
- Fuite du seuil :
  (val_split_mode = same_as_test : sur quelles images le seuil est réglé ? Pourquoi c'est un problème ?)
  Ici, avec same_as_test, la validation est une copie du test : le seuil a été réglé sur les mêmes images que celles qui mesurent le F1.
  Le seuil est basé sur les données de validations. Basé le seuil sur le test, biaiserait les résultats vers le test, ce qui nous permettrait pas de savoir si le seuil est si bien que ça, car les mesures pour juger de si le système marche se base sur les données de test.
  Si une personne connait les questions de l'examen d'histoire en avance et a une bonne note, peut on vraiment dire qu'il maitrise le sujet ?
  L'AUROC ne serait pas impacté car il ne choisit pas de seuil, alors que le F1 se basera sur les résultats données avec le seuil utilisé, il sera donc optimiste.
  C'est le travail de la 2e semaine où nous séparerons les données validation des données test.

- Reproductibilité :
  (pixel_AUROC différent à la 6e décimale entre deux runs : pourquoi ? Que faire ?)
  Cela s'explique par le premier patch choisi, car si le premier patch est différent alors l'évolution du coreset est différent donc banque légèrement différente, impacte donc les distances au plus proche voisin, ce qui explique donc les scores différents. Pour pouvoir avoir les mêmes résultats, il faut les mêmes premiers patchs, ce qui peut être un paramètre tel que le seed. 
  Il existe une deuxième cause possible, que la graine ne corrige pas. Sur GPU, les additions en float32 ne se font pas toujours dans le même ordre, et (a + b) + c ≠ a + (b + c) à la dernière décimale près

## Questions ouvertes
- MVTec AD n'a pas de dossier de validation. Il faudra donc découper une partie du test pour en faire une. Qu'est-ce que ça coûte ?
- Pourquoi le F1 de bottle n'est pas à 1, alors que le seuil a été réglé sur le test ?
- Que donne l'AUPRO, la métrique pensée pour les petits défauts, plutôt que l'AUROC pixel ?
- Est ce que l'impacte du premier patch varie en fonction des problèmes tel que bottle vs screw ? Et en fonction par exemple du ratio pour le coreset ?





# Séance 3 : 23 au 27 octobre 2026, train.py et les 8 runs

## Ligne de commande
- argparse :
  (À quoi ça sert ? `required` ou `default` : comment je choisis ? Que fait `choices` ?)
  "argparse" permet de pouvoir passer des arguments/paramètres dans un script python.
  "required" fait en sorte que l'on est obligé de donner une valeur pour un argument du script.
  "default" fait en sorte que si il n'y a pas de valeur pour un argument, on met celui qui a été mis par défaut dans argparse.
  "required" vs "default" : cela dépend de l'argument, par exemple, une graine peut être choisie par défaut car son importance n'est pas la même que pour le choix du model utilisé ou du dataset utilisé où l'on va plutot utilisé "required" 
  `choices` permet de restreindre les choix possibles d'un argument.
- `python -m inspection.train` contre `python src\...\train.py` :
  (Différence ? Pourquoi `-m` ici ? Pourquoi `src.inspection` ne marche pas ?)
  Avec `python -m`, on va chercher à executer un module python, alors que sans le `-m`, on l'execute le script.
  `src` est un simple dossier de rangement, pas un paquet Python. C'est là où l'on va chercher les scripts où se trouve le code. C'est un standard.
- `python3` sous Windows :
  (Qu'est-ce qui s'est passé ?)
  Pour pouvoir lancer les différents modèles, ils nous faut les librairies et donc l'environnement sauf que `python3` n'utilise pas l'environnement contruit mais un autre donc il faut utiliser `python`.

## Organisation du code
- Une fonction, un rôle :
  (Pourquoi `train()` reçoit des valeurs et pas `args` ? Pourquoi le JSON est écrit dans `main()` ?)
  `train()` reçoit des valeurs et pas `args`, car ce n'est pas le rôle de train, son objectif est de lancer l'entrainement d'un modèle avec le dataset donné. De plus, il devient plus difficile d'utiliser `train()` dans d'autres contextes avec `args`.
  Dans le meme principe que dit précédemment, ce n'est pas le rôle de `train()` mais de l'appelant de décider de ce qu'il fait du résultat.
- Imports :
  (Lesquels en haut du fichier, lesquels dans `train()`, et pourquoi ?)
  On choisit d'importer les standards et les imports léger en haut du script car ils sont léger à importer alors que les autres plus lourd, on préfère les importer si c'est vraiment nécessaire. L'autre raison est que certain import ne s'installe pas avec le CI, ce qui créerait des erreurs et ne lancerait rien.
- Code jamais exécuté :
  (L'histoire de `model.export`, et la règle que j'en tire.)
  Nous utilisions une méthode qui n'existait pas donc plutot que de la laisser et créer des erreurs si utilisé, nous l'avons enlevé.
  code jamais exécuté = code cassé jusqu'à preuve du contraire, on le teste ou on le retire

## Reproductibilité
  (Expérience : deux runs avec la même graine, résultat ? Quelle cause de la séance 2 est confirmée ?)
  Deux runs avec les mêmes paramètres ainsi que la meme seed donnent les mêmes résultats, ce qui coincide avec l'hypothèse de la scéance 2 (dans "Pièges à corriger plus tard") où l'on supposait que le choix du premier patch impactait les résultats, alors nous avions supposé que la seed permettrait de résoudre ce porblème car elle permettrait de garder le meme permier patch.

## PatchCore contre PaDiM
  (Tableau des 8 runs. Pourquoi PaDiM s'effondre sur screw ? Pourquoi égalité sur carpet ? Quels écarts sont dans le bruit de la graine ? Temps d'entraînement ?)
  La raison de pourquoi PaDim s'effondre sur screw est en raison de son mécanisme où il doit modéliser chaque position de la grille par une gaussienne où pour screw, une case de l'image peut être du fond, un filetage ou bien la tête car les vis n'ont pas toujours les mêmes positions, il n'y a donc pas de "forme normal" par case. Ce qui est à l'inverse plutot bien gérer par PatchCore où on lui demande si il a déjà vu ce patch dans sa banque mémoire, ce qui n'implique pas la position.
  Comment expliquer que le problème de carpet renvoie une quasi égalité ? Cela s'explique par la texture, où les motifs se répètent partout dans l'image, donc chaque case sera très similaire. Ici, la position ne porte pas d'informations particulières, ce qui permet à PaDiM de rivaliser avec PatchCore.
  Nous avons pu remarquer avec le peu de run que l'on a fait avec des graines différentes, que celle-ci peut faire bouger les résultats d'environ 8e-3. Ce qui nous permet de dire que l'on ne peut pas dire quel modèle est meilleur pour bottle car la différence est inférieur à l'écart créé par le bruit, alors que ce n'est pas le cas pour screw où la différence est réelle. (FAUX, voir Plusieurs graines)
  PaDiM prend environ 1min, et PatchCore de 2 à 4min.

## Plusieurs graines
| Model | Category | Type | Mean Image AUROC ± Std | Mean Pixel AUROC ± Std |
|-------|----------|------|------------------------|------------------------|
| padim | bottle | object | 0.997 ± 0.002 | 0.979 ± 0.001 |
| patchcore | bottle | object | 1.000 ± 0.000 | 0.986 ± 0.000 |
| padim | carpet | texture | 0.969 ± 0.013 | 0.989 ± 0.001 |
| patchcore | carpet | texture | 0.987 ± 0.001 | 0.991 ± 0.000 |
| padim | metal_nut | object | 0.956 ± 0.011 | 0.953 ± 0.008 |
| patchcore | metal_nut | object | 0.998 ± 0.001 | 0.987 ± 0.000 |
| padim | screw | object | 0.792 ± 0.038 | 0.977 ± 0.002 |
| patchcore | screw | object | 0.964 ± 0.003 | 0.989 ± 0.000 |

- Pourquoi refaire les runs avec plusieurs graines ?
  (Qu'est-ce qu'une seule paire de runs ne permettait pas de conclure ?)
  Refaire plusieurs runs nous permet de savoir l'impacte qu'à l'aléatoire. Une graine permet également de reproduire une run à l'identique, là où l'aléatoire a un impacte. Faire plusieurs runs nous permet également d'estimer le bruit et de connaitre de façon plus général les capacités du modèles.
- Ce que j'ai mesuré :
  (5 graines, quelles métriques, quel script ? Moyenne et écart-type.)
  Nous avons utilisé 5 graines, deux statistiques (Moyenne et Ecart-type) sur deux métriques AUROC image et pixel, les deux modèles ainsi que 4 datasets, généré les 40 runs via `train.py` et analyser le tout via `summarize.py`. 
  Nous pouvons remarquer en regardant le tableau que PatchCore est beaucoup plus stable vis-à-vis de l'aléatoire, ce qui n'est pas le cas de PaDiM (de 0 à 0.003 pour PatchCore et de 0.002 à 0.038 pour PaDiM). Meme PaDiM reste assez stable sur AUROC pixel (de 0 pour PatchCore et de 0.001 à 0.008 pour PaDiM).
  Nous pouvons également remarquer que selon le problème/dataset, l'aléatoire a une part plus où moins importante, ce qui peut paraitre logique avec la difficulté des problèmes et hypothétiquement la taille des datasets.
  Il est important de dire que les résultats que nous avions pour la graine 42 ne sont pas forcement les moyennes obtenues des différentes graines. 
- `stdev` contre `pstdev` :
  (Quelle différence ? Pourquoi n − 1 ici ?)
  `stdev` travaille sur un échantillon (c'est stdev qui utilise "n-1").
  `pstdev` travaille sur une population.
  La raison du n-1 est que la moyenne est calculé sur ces mêmes graines, les valeurs sont donc en moyenne plus proches de leur propre moyenne que de la vraie, et diviser par n sous-estime l'écart. Diviser par n − 1 corrige ce biais.
- Résultats :
  (Écart-type de PatchCore contre PaDiM ? Qu'est-ce qui a changé par rapport aux conclusions avec la seule graine 42 : carpet, estimation du bruit ?)
  Pour les textures tel que `carpet`, PatchCore est devant et plus stable pour image AUROC, PaDiM obtient des résultats qui varie plus. Alors que pour pixel AUROC, les deux modèles sont à peu près équivalent, les motifs qui se répètent au travers de l'images donc la position dans l'image n'a que peu d'influence.
  Ces résultats ne sont pas les mêmes qu'avec la gaine 42 seule où l'on concluait sur une quasi-égalité.
- Pourquoi PaDiM est-il instable ?
  (Ce que fait `torch.randperm` dans le code de PaDiM. Pourquoi PatchCore est-il stable ?)
  Pour PaDiM, 100 dimensions sont gardées au hasard parmi 448, sachant que certaines dimensions sont plus au moins informatives, leur influence varie et impacte les résultats. Quant à PatchCore, la seule vrai part de hasard est le premier patch choisi pour le coreset, mais son effet diminue en fonction du nombre de patchs gardés pour le coreset, par exemple, quelle est l'influence d'un patch parmi 20 000 d'entre eux (bottle). 
- Comparer deux modèles :
  (La méthode écart contre bruit, sur bottle et screw.)
  Changer la seed fait bouger les scores de 0 à 0.003 pour PatchCore et de 0.002 à 0.038 pour PaDiM, donc:
  - bottle (1.000 ± 0.000 vs 0.997 ± 0.002): la différence (0.003) est environ presque celle du bruit, donc aucun des modèles ne peuvent être différenciés;
  - screw (0.964 ± 0.003 vs 0.792 ± 0.038): la différence (0.17) est plus de 4 fois le bruit, donc la différence est réelle.
- Erreur de comparaison :
  (Les backbones par défaut sont différents. Qu'est-ce que ça change à mes conclusions ?)
  Les deux modèles n'utilisent pas la même base pour représenter les images donc nécessairement, il est plus difficile de comparer les méthodes à armes égales. On ne compare plus seulement la méthode pour retrouver l'erreur mais aussi la façon de représenter les images et leurs erreurs. Donc 2 problèmes et pas 1.

## Questions ouvertes
- Comparer PatchCore à PaDiM avec `backbone="wide_resnet50_2"`.
- 5 graines suffisent-elles ?





# Séance 4 : 29 octobre 2026, choisir le seuil

## Pourquoi un split de validation
- D'où viennent les images pour choisir le seuil ?
  (Que contient le train de MVTec ? Où sont les seules images défectueuses ?)
  Actuellement les images pour choisir le seuil viennent du dataset de test. 
  Les images défectueuses sont dans le dataset test et pas train, car le dataset train est utilisé pour définir ce qu'est une bonne pièce, en mettre des mauvaises ferait que des mauvaises pièces seraient jugées comme bonnes.
- Pourquoi les retirer de la mesure finale ?
  (Lien avec la fuite `same_as_test` de la séance 2.)
  Il faut retirer les images qui ont servi au choix du seuil car ce choix est biaisé et donnera un resultat optimiste.
  L'idée serait donc de créer un dataset de validation extrait du dataset de test. ("extrait" donc plus dans le dataset de test)
- Le prix à payer :
  (Qu'est-ce qu'on perd en taillant la validation dans le test ?)
  Le coût, c'est de réduire les données utilisées pour juger le modèle. Par exemple, avec 20 good, le taux de faux rejet évolue de 5% en fonction du nombre de faux rejet alors qu'avec 10 good, ce serait 10%, donc on aurait une analyse moins précise du modèle. Ce serait pareil pour les autres métriques.

## Stratifier
- Le risque d'un découpage au hasard :
  (Un défaut rare entièrement d'un côté : que se passe-t-il dans chacun des deux cas ?)
  Un découpage au hasard pourrait par exemple mettre de côté un défaut rare que ce soit dans le dataset de validation ou de test, ce qui causerait un mauvais choix de seuil ou une mesure imprécise du modèle. 
- Stratifier sur quoi ?
  (Quels groupes ? Quelle fonction en Python ?)
  Pour éviter d'oublier des défauts dans un dataset, il faudrait s'assurer de une moitié de chaque groupe pour chaque dataset où un groupe serait soit un type de défauts soit les bonnes pièces.
  La fonction utilisée serait `sklearn.model_selection.train_test_split(..., stratify=types, random_state=...)`
- Vocabulaire :
  (Positif et négatif dans ce projet.)
  Dans ce projet, nous cherchons à détecter les anomalies, donc les positifs sont les pièces défectueuses et les négatifs sont les bonnes pièces.

## Petits effectifs
- Que vaut une bonne pièce rejetée dans le taux de faux rejets ?
  (Avec 20 good, puis avec 10 good.)
  Un faux rejet couterait 10% sur le taux de faux rejet avec 10 good, contre 5% avec 20 good.
- Ce que j'en tire pour mes résultats :
  (Paliers, comptes avec les taux, pareil pour le rappel ?)
  Moins de données rend moins précis l'analyse du modèle. Plus y a de bonnes données variées, plus l'analyse sera précise.
  Avec 10 good, le taux de faux rejets évolue de 10% par paliers, donc si on a 0 faux rejets dans notre analyse, on ne sait pas différencier 0% de 8%.
  Avec le rappel, le problème est plus fin car nous avons plus de données sur les pièces défectueuses dans le dataset de test. Avec environ 31 mauvaises pièces, on aurait des paliers de 3%.


## Le seuil par le coût
- La règle de décision :
  (Quand une pièce est-elle KO ? Que fait baisser le seuil ?)
  Une pièce est dite KO quand son score est supérieur ou égal au seuil choisi, car plus on se rapproche de 0 plus on ressemble à une bonne pièce.
  Baisser le seuil impliquerait d'accepter plus de faux rejet (rejet de bonnes pièces) mais rejeter aussi plus de mauvaises pièces.
- `cost_fn=10` contre `cost_fn=1` :
  (Le seuil monte ou descend ? Pourquoi ?)
  Avec cost_fn=10 contre cost_fn=1, le seuil va privilégier le fait de corriger les défauts non détectés par rapport aux bonnes pièces rejetées, le seuil descend donc.
- Pourquoi pas le seuil qui maximise le F1 ?
  (Que suppose le F1 sur le coût des deux erreurs ?)
  `F1 = 2·TP / (2·TP + FP + FN)`, où FP sont les bonnes pièces rejetées et les FN sont les défauts ratés.
  Dans le dénominateur de `F1`, `FP` et `FN` comptent pour 1 et `TP` 2, alors `FP` et `FN` ont le même poids, 1, donc cela implique que rater un défaut ou rejeter une bonne pièce fait baisser le F1 exactement autant. Cela suppose que les deux types d'erreurs se valent alors qu'en production, on préfère éviter plus les défauts ratés que les bonnes pièces rejetées.
  En conclusion, le F1 suppose `cost_fn = cost_fp`, alors que la règle par le coût nous laisse fixer ce rapport (10, 100…).
  Autre limite : L'immense majorité des pièces sont bonnes (les TN). F1 ne le prend pas en compte. Faire passer plus de bonnes pièces ne change rien au F1.

## Le seuil collé au défaut
- Le bug :
  (Quels étaient les seuils candidats ? Quel seuil était choisi sur bottle ? Que devient un nouveau défaut à 37 ?)
  Les seuils candidats précedemment étaient les scores uniques des différentes pièces.
  Le seuil qui était choisi était le score minimum des pièces défectueuses (38), cela impliquait qu'une pièce défectueuse avec un score légèrement plus faible (exemple 37), meme minime, était comptée comme non défectueuse. 
- Pourquoi c'est le pire côté :
  (Avec `cost_fn=10`, de quel côté faut-il garder de la marge ?)
  En production, on préfère rejeter des bonnes pièces qu'accepter des pièces défectueuses mais le choix de seuil actuel faisait l'inverse (score minimum des pièces défectueuses). Il faut plutot un seuil qui s'approche du score maximum des bonnes pièces.
- Pourquoi les tests ne l'ont pas vu :
  (Qu'est-ce qu'ils vérifiaient ? Qu'est-ce qu'ils ne vérifiaient pas ?)
  Ils vérifiaient que les seuils fonctionnaient mais ils ne regardaient pas la cohérence du seuil. Les tests actuellement regardaient seulement le coût, le rappel et les faux rejets sur les données utilisées pour choisir le seuil. Sauf que dans l'intervalle de bottle par exemple, toutes les valeurs entre 28.4 et 38 nous donnaient un même cout, il ne prenait pas en compte l'existance d'une marge en cas de nouvelles pièces. 
- La correction :
  (Milieux entre scores uniques, `-inf` et `+inf` : à quoi sert chacun ?)
  Ca nous permet d'avoir les cas où tout est refusé (`-inf`) ou tout est accepté (`+inf`). 
  Nous avons pris plutot le milieu entre les différents candidats pour pouvoir avoir une marge dans le cas où il y aurait une nouvelle pièce.
- Écrire le test avant :
  (Pourquoi vérifier qu'il échoue avec l'ancien code ?)
  Pour prouver que l'ancienne méthode ne marchait pas dans ce cas, donc également que le test est capable de trouver le bug, et pour vérifier que notre nouvelle méthode marche. 
- Pièges numpy rencontrés :
  (`np.append` avec 3 valeurs)
  `np.append(arr, values, axis)` ne prend que 2 valeurs à coller : la 3e (`np.inf`) était prise comme axe, d'où l'erreur. On utilise `np.concatenate([[-np.inf], scores, [np.inf]])`.
  `a[:-1] + a[1:] * 0.5` calcule d'abord la multiplication : il faut des parenthèses, `(a[:-1] + a[1:]) * 0.5`.

## Proportion de défauts : validation contre ligne
- Sur la validation :
  (Combien de défauts pour 10 bonnes ? Un défaut pèse combien de bonnes, en nombre d'exemples ?)
  Il y a 31~32 défauts pour 10 bonnes. On a donc 3 défauts pour 1 bonnes, soit les défauts sont trois plus nombreux.
- Sur une ligne :
  (Mêmes questions, avec 1 défaut pour 100 pièces.)
  On aurait 1 défaut pour 99 bonnes, donc à l'inverse ici, les bonnes sont 99 fois plus nombreuses.
- Conséquence sur le seuil :
  (`cost_fn × FN + cost_fp × FP` compte les erreurs de la validation. Le seuil choisi est-il trop bas ou trop haut pour la ligne ? Pourquoi ?)
  Le problème de ce deséquilibre est qu'il impacte la fonction de cout, car la part de bonnes pièces est beaucoup plus élevé et potentiellement il y aura plus de FP, ce qui rend cela moins comparable. Donc si il y a trop de pièces défectueuses, le seuil serait potentiellement trop bas, et à l'inverse, si il y a trop de bonnes pièces, le seuil serait trop haut, car le déséquilibre des classes n'est pas pris en compte.
  Exemple: Le modèle rate 10 % des défauts et rejette 10 % des bonnes, avec cost_fn=10 et cost_fp=1 :
  |                   | Validation (31 défauts, 10 bonnes) | Ligne (10 défauts, 990 bonnes) |
  |-------------------|------------------------------------|--------------------------------|
  | Coût des FN       | 3*10=30                            | 1*10=10                        |
  | Coût des FP       | 1*1=1                              | 99*1=99                        |
  | Erreur qui domine | FN très largement                  | FP assez largement             |
  Sur la validation, les FN dominent donc le seuil descend ; sur la ligne, ce sont les FP. Le seuil choisi sur la validation est donc trop bas pour la ligne.
- Comment corriger :
  (Idée à trouver : remplacer les comptes par des taux ? Où intervient la proportion de défauts ?)
  L'idée potentielle serait d'utiliser le taux de pièces défectueuses acceptés pour FN et le taux de bonnes pièces refusées pour FP. Ce qui balencerait un peu plus même si, le nombre de pièces défectueuses comparées aux bonnes (et inversement) aura quand meme un impact. Pareil que sur un autre problème, la précision, 10 pièces veut dire des paliers de 10%.
  Cela était pour corriger le déséquilibre des données, ce qu'il manque c'est l'information de la ligne.
  Pour 1000 pièces : 1000·p défauts, dont 1000·p·taux_FN ratés ; 1000·(1−p) bonnes, dont 1000·(1−p)·taux_FP rejetées.
  Coût par pièce : `cost_fn × p × taux_FN + cost_fp × (1 − p) × taux_FP`.
  Les taux retirent le déséquilibre du test, p remet celui de la ligne. p est une donnée de production, pas un réglage du modèle.
  Avec p = 0.5, on retrouve les taux seuls : ça suppose 50 % de défauts.
  Avec p = 0.01, cost_fn = 10 : poids 100 (FN) contre 990 (FP), donc le seuil monte.
  Les deux erreurs pèsent autant quand cost_fn / cost_fp = (1 − p) / p, soit 99 pour p = 0.01.
  Limite : avec 10 bonnes pièces, le taux de faux rejets avance par paliers de 10 %.

## Récupérer les scores
- Le checkpoint :
  (Où anomalib l'écrit-il ? Comment le recharger ?)
  anomalib l'écrit dans `results/<Modèle>/MVTecAD/<catégorie>/vN/weights/lightning/model.ckpt`, mais rien ne relie un vN à sa graine. On réentraîne donc dans le script (~1 min sur bottle)
- Ce que renvoie `engine.predict` :
  (Type, champs utiles : score, label, chemin. Comment je retrouve le type de défaut ?)
  Une liste d'`ImageBatch` (3 batches pour les 83 images de bottle). Champs utiles : `image_path` (liste de str), `gt_label` (tensor de booléens, converti avec `.int().tolist()`), `pred_score` (tensor de float). Le type de défaut est le dossier parent : `Path(path).parent.name`. `pred_label` est à ignorer : il vient du seuil fuité.
- Normalisation d'anomalib
  Par défaut, le score est centré sur le seuil fuité (0.5 = son seuil) et coupé à [0, 1], d'où les 1.0000. On la désactive avec `PostProcessor(enable_normalization=False)`. Scores bruts sur bottle : bonnes au max à 28.4, défauts au min à 38.0, donc parfaitement séparable.

## Questions ouvertes
- Est ce que stratifier sur les positions des bonnes pièces quand nécessaire serait une bonne idée ? (tel que `screw`)
- Décaler le seuil selon le coût en modélisant les distributions de scores.
- Comment connaître p en pratique, et que faire s'il change ?





# Séance 5 : 4 au 6 novembre 2026, un seuil mesuré honnêtement

## `defect_rate` dans threshold.py
- Valeur par défaut :
  (`None`, 0.5 ou 0.01 ? Que suppose `None` ?)
  `None` par défaut, car p est là comme paramètre pour ajouter du réalisme : c'est une option pour confronter le laboratoire à la réalité terrain. Avec `None`, le coût reste en comptes, ce qui suppose que la ligne a la même proportion de défauts que la validation (environ 3 défauts pour 1 bonne). `None` n'est donc pas neutre.
- p = 0 ou p = 1 :
  (Alerte ou erreur ? Que se passe-t-il à p = 0 ?)
  Mon premier réflexe était d'autoriser avec une alerte. Mais à p = 0, le coût se réduit à `cost_fp × taux_FP`, donc le seuil optimal est `+inf` : on ne rejette rien. En batch, personne ne lit l'alerte, `+inf` est écrit dans `threshold.json` et la production accepte tout. On lève donc un `ValueError` si p n'est pas strictement entre 0 et 1.
- Ce que garde `threshold.json` :
  (Pourquoi stocker `defect_rate`, même à `None` ? Pourquoi sans valeur par défaut dans `save_threshold` ?)
  Mieux vaut plus de détails que pas assez : on garde tout ce qui a servi à choisir le seuil (`cost_fn`, `cost_fp`, `defect_rate`). `null` veut dire « coût en comptes ». Le paramètre est obligatoire pour qu'un oubli donne une erreur, au lieu d'un fichier qui mentirait.
- Le calcul à la main :
  (Données du test, `cost_fn=10`. Quel seuil gagne à p = 0.5 ? À p = 0.01 ?)
  | Seuil | taux_FN | taux_FP | coût p = 0.5 | coût p = 0.01 |
  |-------|---------|---------|--------------|---------------|
  | 0.225 | 0       | 0.5     | 0.25         | 0.495         |
  | 0.35  | 0.5     | 0.25    | 2.625        | 0.2975        |
  | 0.65  | 0.5     | 0       | 2.5          | 0.05          |
  À p = 0.5, 0.225 gagne avec un rappel de 1. À p = 0.01, 0.65 gagne avec un rappel de 0.5 : rater la moitié des défauts coûte moins cher que rejeter 25 % des bonnes pièces sur une ligne à 99 % de bonnes.
- Un test vert qui ne prouve rien :
  (Pourquoi `default.cost != with_defect_rate.cost` ne suffisait pas ?)
  Le test passait avec et sans le bug. Coût de `None` pour le seuil choisi (FN = 0, FP = 2 sur 4) : 2.0 avec le code correct (comptes), 0.5 avec le code buggé (taux). Avec `defect_rate=0.5`, c'est 0.25. Les deux versions sont différentes de 0.25, donc `!=` ne distinguait rien. On vérifie maintenant la valeur exacte, `default.cost == 2.0` : avec le bug, le test échoue. Un test doit échouer si le code est faux, d'où l'intérêt de le voir échouer au moins une fois.
- Pièges Python :
  (`== None`, `payload.get`, `==` sur des flottants)
  Le standard python pour vérifier l'égalité avec `None` est `... is None` et pas `... == None` (ce que j'avais mis à la base).
  Quand on voulait récupérer une valeur, si elle était manquante, on voulait une erreur, ce qui n'est pas le cas avec `payload.get` qui renvoie `None` quand la valeur est absente.
  Un float est stocké en binaire sur 53 bits. 1/3 a une écriture binaire infinie, donc il est arrondi. Selon le calcul, l'arrondi tombe différemment : `2/3` donne 0.6666666666666666 et `1 - 1/3` donne 0.6666666666666667. `==` les dit différents. `pytest.approx` compare avec une tolérance. Pour des valeurs exactes en binaire (1/4, 1/2) ou des entiers, `==` suffit.

## Le découpage validation / test
- Le premier bug :
  (Qu'est-ce que je découpais ? Pourquoi chaque moitié contenait les 160 images ?)
  Je voulais séparer le dataset test initial en deux autres datasets, un de validation et un de test. Pour cela, je prenais la liste des défauts pour les séparer en deux sauf que cela ne permet pas de les séparer car chaque sub list contenait ces mêmes défauts, donc les deux datasets prenaient tous les éléments du dataset initial. Les séparer seulement par les types de défauts étaient donc une erreur bête.
- Une graine séparée pour le découpage :
  (Pourquoi pas la même que celle du modèle ?)
  Avec deux graines séparées, je peux garder le modèle fixe et ne faire varier que le découpage, pour mesurer à quel point le seuil dépend des images tombées en validation.
- Les groupes impairs :
  (41, 25, 23 images : comment se répartissent-elles ?)
  Une moitié prend une image de plus : 41 good → 20/21, 25 scratch_neck → 13/12, 23 → 11/12. Un écart d'une image sur 12 (environ 4 %), sans conséquence.

## `evaluate_threshold`
- Pourquoi dans threshold.py :
  (Que risque-t-on avec deux copies de la règle `>=` ?)
  Si l'on fait deux fois la même chose dans deux fichiers différents et que l'on veut modifier la méthode, on peut le corriger dans un fichier mais oublier de le faire dans l'autre, ce qui peut causer différents problèmes tel que de faux tests ou mauvais résultats.
- Les tests :
  (Pourquoi « FN + TP = nombre de défauts » est un test faible ? Pourquoi FN et FP doivent être différents ? Le cas limite ?)
  « FN + TP = nombre de défauts » est vrai pour n'importe quel seuil, et même avec une règle fausse (`>` au lieu de `>=`, ou FN et FP inversés) : il ne peut donc pas détecter ces bugs. On vérifie plutôt des comptes exacts calculés à la main. FN et FP doivent avoir des valeurs différentes (1 et 2) : sinon, une inversion donnerait le même résultat et passerait inaperçue. Le cas limite (un score exactement égal au seuil doit être KO) est le seul test qui distingue `>=` de `>`.

## Premier résultat honnête (split_seed 42)
- Les chiffres :
  | | Seuil | Rappel val → test | Faux rejets val → test | Coût val → test |
  |---|---|---|---|---|
  | `None` | 30.57 | 1.000 → 0.932 (FN 0 → 4) | 25 % → 14 % (FP 5 → 3) | 5 → 43 |
  | `0.01` | 32.90 | 0.850 → 0.797 (FN 9 → 12) | 0 % → 9.5 % (FP 0 → 2) | 0.015 → 0.115 |
- Mes prédictions et ce qui s'est passé :
  (La pièce à 35.78 ? Faux rejets plus élevés sur le test ?)
  La bonne pièce à 35.78 risquait de devenir un faux rejet : confirmé avec 0.01, le seuil est collé au good max de la validation (32.83). Je pensais que les faux rejets seraient plus élevés sur le test, car good max y est plus haut et un faux rejet coûte cher avec peu de valeurs. Vrai avec 0.01 (0 → 2), faux avec `None` (5 → 3) : le seuil 30.57 est bas, en plein dans la masse des bonnes pièces (moyenne ~29). Le nombre de bonnes rejetées dépend alors du hasard du découpage, et 2 pièces d'écart suffisent à passer de 25 % à 14 %.
- Ce que ça montre :
  (Combien de fois plus cher sur le test ?)
  Nous avons pu donc confirmer que le coût mesuré sur la validation était beaucoup trop optimiste, car nous pouvons le voir sur le tableau ci dessus, le coût est au moins 7 fois plus élevé pour le dataset de test que pour le dataset de validation quand on choisit le seuil sur le dataset de validation.

## 20 découpages
- Les chiffres (moyenne, min–max sur le test) :
  | cost_fn | p | Seuil | Rappel | Faux rejets |
  |---|---|---|---|---|
  | 10 | None | 29.73 (29.46–30.38) | 0.987 (0.949–1.000) | 27.5 % (19.0–45.0) |
  | 10 | 0.01 | 34.50 (31.98–35.97) | 0.737 (0.550–0.898) | 6.6 % (0.0–25.0) |
  | 100 | None | 29.73 (29.46–30.38) | 0.987 (0.949–1.000) | 27.5 % (19.0–45.0) |
  | 100 | 0.01 | 31.96 (29.94–33.14) | 0.875 (0.797–0.983) | 14.1 % (0.0–28.6) |
- Mes prédictions :
  (Quel seuil varie le plus ? Que fait `cost_fn=100` ?)
  Le seuil varie plus avec 0.01, car il est collé au good max : confirmé (écart-type 1.50 contre 0.26). La vraie raison : c'est l'extrême de 20 bonnes pièces contre celui de 60 défauts. Avec `cost_fn=100`, le seuil baisse et les faux rejets montent, car on accepte moins de pièces défectueuses et on compense par des faux rejets : confirmé (34.5 → 32.0, 6.6 % → 14.1 %).
- Le découpage 42 :
  (Était-il représentatif ?)
  Le test avec une seule seed (42) n'était pas du tout représentatif, car nous avions eu 30.567 comme seuil avec `None`, ce qui est plus élevé que le maximum trouvé sur les 20 seeds utilisées juste après. Et avec `0.01`, il nous donnait 32.9 alors que la moyenne des 20 seeds est 34.5. Si nous en étions resté là, nous aurions fait des conclusions hâtives et basées sur un tirage atypique
- `None` ne bouge pas avec `cost_fn` :
  (Pourquoi le même seuil avec 10 et 100 ?)
  Avec `cost_fn=10`, le rappel de validation vaut déjà 1.0 : FN = 0. Le seuil est juste sous le défaut le plus bas de la validation. Augmenter `cost_fn` multiplie un FN qui vaut 0, donc le coût de ce seuil ne change pas. Et le descendre encore ne rattraperait aucun défaut, il ajouterait seulement des faux rejets. Le seuil reste donc le même pour tout cost_fn assez grand. 

## Petits effectifs, en vrai
- Ce qui est fiable :
  (Paliers du rappel et des faux rejets)
  On a plus de précision sur les pièces défectueuses, car les paliers sont plus petits : 1 défaut = 1.7 %, 1 bonne pièce = 5 %. Il est donc assez dure de tirer des conclusions sur les performances du modèle, notamment surtout en ce qui concerne les infos sur les bonnes pièces, en prenant en compte les cas atypiques et le palier élevé, les résultats bougent énormement. Pareil pour les infos sur les défauts même si le palier est plus faible. 
- La règle de trois :
  (Que veut dire 0 faux rejet sur 20 ?)
  Avec 0 erreur sur n pièces, on peut seulement dire que le vrai taux est inférieur à 3/n, avec 95 % de confiance. 0 faux rejet sur 20 veut donc dire « moins de 15 % », pas « 0 % ». D'où vient le 3 : si le vrai taux est p, la probabilité de ne voir aucune erreur sur n pièces est (1 − p)^n ≈ e^(−pn). Elle tombe à 5 % quand pn ≈ 3, car ln(0.05) ≈ −3.

## Questions ouvertes
- Peut-on déployer PatchCore sur screw avec cost_fn=100 et p=0.01 (12.5 % de défauts ratés, 14 % de faux rejets) ?
- Mettre `cost_fn`, `cost_fp` et `defect_rate` dans `OperatingPoint`, et les retirer des paramètres de `save_threshold`.
- Sauvegarder les scores pour ne plus réentraîner à chaque lancement.





# Séance 6 : 10 au 12 novembre 2026, evaluate.py

## Le cache des scores
- Pourquoi un cache :
  (Combien coûte un recalcul des scores ? Qu'est-ce qui change d'un appel à l'autre, et qu'est-ce qui ne change pas ?)
  En fonction des modèles et données utilisées, lancer le calcul du score peut etre plusieurs minutes. En gardant les mêmes paramètres et en utilisant une meme seed, on peut relancer exactement le même calcul et avoir les mêmes scores/résultats, donc pour éviter de le recalculer, pourquoi ne pas sauvegarder le score, c'est le cache.  
- Où ranger les fichiers :
  (Dans results/ directement, ou dans un sous-dossier ? Dans git ou pas ?)
  Il ne faut pas les mettre directement dans results/, où sont déjà les *_results.json de la semaine 1. J'avais proposé results/saved_runs/ : on a pris results/scores/. Ces sauvegardes ne vont évidemment pas sur git (elles contiennent en plus des chemins absolus vers mon disque).
- Le nom du fichier :
  (Que doit contenir le nom ?)
  Tout ce qui fait varier les scores : modèle, catégorie, graine du modèle. Sinon, un second lancement relit les scores du premier sans rien dire. split_seed n'y est pas, car il ne change pas les scores, seulement leur découpage. La normalisation est fixée à `false`, notée dans le fichier, et marqué `_raw` dans le nom du fichier (car lui aussi change les valeurs).
- Le piège JSON :
  (JSON relit les tuples comme des listes, et `set` refuse les listes. Comment corriger ?)
  J'avais proposé d'enregistrer {validation: [...], test: [...]}. Mais le cache garde les 160 scores avant découpage, sinon il faudrait un fichier par split_seed, et la séparation en validation et test est suffisamment rapide. On reconstruit donc les tuples à la relecture, dans `load_scores` qui lit le JSON, et récupère les 160 scores qui sont représentés par une liste de dictionnaires (nécessaire pour JSON), où chaque tuple est recréé via le dictionnaire correspondant.
- Format :
  (Pourquoi du JSON suffit pour des floats ?)
  Python écrit un float en JSON avec assez de chiffres pour retrouver exactement la même valeur à la relecture : les chiffres sont identiques au chiffre près, pas seulement proches. Un CSV en `:.3f` aurait arrondi les scores, et le seuil aurait pu changer.
- Ce qu'on enregistre en plus des scores :
  (Pourquoi `normalize: false` et la version d'anomalib ? Pourquoi `importlib.metadata` plutôt que `anomalib.__version__` ?)
  Il nous faut d'autres informations pour être sûr que le score ne change pas :
  - `normalize: false` : les scores changent en fonction des valeurs utilisées dans la normalisation, si celles ci sont différentes, elle rend les scores incomparables.
  - la version d'anomalib : nous ne controlons pas les changements de code pour une librairie, si celui ci change, cela peut potentiellement affecter le score.
  Nous avons utilisé `importlib.metadata` plutot que `anomalib.__version__` car l'import de la librairie `anomalib` est inutilement lourd et la CI n'installe pas cette librairie.
- Le piège `path` :
  (Quelle variable écrasait laquelle ? Qu'aurait-on perdu ?)
  Dans `save_scores`, `path` était à l'origine le fichier JSON de sortie, mais la boucle réutilisait ce même nom pour le chemin de chaque image. À la fin de la boucle, `path` valait le chemin de la dernière image MVTec, et le JSON aurait écrasé cette image du dataset. Résolu en renommant la variable de la boucle `image_path`. `path` est un nom trop générique pour être réutilisé sans risque.

## Les coûts dans OperatingPoint
- L'idée :
  (Pourquoi mettre `defect_rate`, `cost_fn` et `cost_fp` dans le point ?)
  C'est moi qui ai posé la question avant de lancer l'étape 3 : ne fallait-il pas mettre defect_rate dans OperatingPoint ? Un point transporte maintenant les paramètres qui ont produit son `cost`, et `save_threshold` les lit dans le point au lieu de les recevoir à part. Un fichier qui mentirait devient impossible.
- Les tests d'abord :
  (Quels tests écrire ou modifier ?)
  Modifier `test_save_and_load_roundtrip`, pour vérifier que les nouvelles données sont bien sauvegardées et rechargeables. On a ajouté `test_point_carries_its_cost_parameters`.
- `save_threshold` :
  (Que devient sa signature ? `{**asdict(point), "cost_fn": ...}` sert-il encore ?)
  Non, `asdict` suffit, puisque tout est dans le point. La signature devient donc `save_threshold(point, path)` car comme dit précedemment les valeurs sont déjà dans point et les remettre pourrait mener à une erreur.

## evaluate.py
- Quel seuil pour la production :
  (20 découpages, 20 seuils. Lequel écrire dans models/threshold.json ?)
  Aucun des 20 : on peut prendre toutes les images. Les 20 découpages servent à mesurer honnêtement la performance. Une fois la mesure faite, plus besoin de garder la moitié des images de côté : le seuil final est choisi sur les 160.
- scikit-learn et la CI :
  (La CI n'installe ni anomalib ni scikit-learn. Que faire ?)
  Ajouter scikit-learn à l'extra `dev` me semblait moins bricolé que l'importer dans la fonction et sauter les tests. Il est léger, et les tests du découpage tournent en CI. anomalib, lui, reste importé dans les fonctions.
- Le découpage en fonctions :
  (Rôle de `load_or_collect_scores`, `split_results`, `evaluate_split`, `summarize`, `main`.)
  `load_or_collect_scores` vérifie que le calcul des scores concernant certains paramètres n'a pas été déjà fait pour éviter de relancer inutilement, il charge donc les scores si déjà produits sinon il lance le calcul, récupère puis sauvegarde les scores. 
  `split_results` permet de découper en deux moitiés stratifiées (validation et test), où chaque type de défaut garde la même proportion dans les deux moitiés.
  `evaluate_split` prend les scores pour les séparer en deux datasets avec `split_results`, puis il choisit en seuil en fonction de validation et ensuite évalue ce seuil sur validation et test, pour ainsi renvoyer deux `OperatingPoint` qui nous donnent les informations du seuil choisi (sur validation) pour le dataset de validation et de test.
  `summarize` récupère une liste de points avec leurs valeurs, et renvoie la moyenne, le minimum, le maximum et l'écart-type de ces points.
  `main` prend les arguments données (modèles, catégorie, seed, costs fn/fp, defect_rate, nombre de génération), et renvoie un résumé sur `n_splits` découpages (20 par défaut) avec `summarize` et les différentes fonctions si dessus, il choisit ensuite le seuil final parmi les 160 images et l'écrit dans `models/threshold.json`.
- Les tests :
  (Que prouve `test_logic_split_results` ? Pourquoi trois points construits à la main pour `summarize` ?)
  Avec `test_logic_split_results`, je voulais vérifier que la répartion de `split_results` serait bien cohérentes et qu'elle prendrait bien en compte le type de défauts, ainsi que m'assurer que les répartitions sont distincts et qu'elles contiennent ensemble les scores en entrée.
  Pour `summarize`, je voulais créer une liste de points et vérifier qu'on retrouve les valeurs exactes.
  Avec `test_save_and_load`, on veut s'assurer que les scores soient bien sauvegardés et peuvent bien être chargés.
- Le nom du rapport :
  (Que se passait-il quand deux runs avec des paramètres différents écrivaient dans le même fichier ?)
  Avant, un run avec d'autres coûts ou une autre graine écrasait le rapport précédent. Maintenant, tout ce qui change le résultat est dans le nom du fichier (modèle, catégorie, graine, `cost_fn`, `cost_fp`, `defect_rate`) : des paramètres différents donnent un rapport différent. Seul `n_splits`, qui joue sur la précision de la mesure plus que sur le résultat, est uniquement dans le rapport. Un run avec un autre `--n-splits` écrase donc encore le rapport, c'est un choix assumé.

## ddof=1
  (Écart-type de population ou d'échantillon ? Pourquoi le second ici ? De combien les chiffres ont-ils bougé par rapport à la séance 5 ?)
  Il y a l'écart-type de population ou d'échantillon, le premier est plus utilisé quand nous avons une population bien définie et fini alors que le second, nous travaillons sur part représentative de celle ci. C'est pour cela que l'on va plutot utilisé la 2e pour plusieurs raisons, nous travaillons sur un échantillon représentatif d'un problème, et nous travaillons également sur plusieurs générations de split mais pas toutes celles possibles.
  L'écart-type est multiplié par √(20/19) ≈ 1.026, soit +2.6 %. La raison précise : la moyenne est calculée sur les mêmes 20 valeurs, ce qui fait paraître l'écart à la moyenne trop petit. Diviser par n−1 corrige ce biais.

## Le seuil final
- Ma prédiction :
  (Près du min, de la moyenne ou du max des 20 seuils ?)
  Plus haut, car le max des bonnes pièces sera possiblement plus haut avec 41 bonnes pièces qu'avec 20.
- Le résultat :
  (32.20, contre une moyenne de 31.96 et un max de 33.14. Pourquoi ma prédiction n'est qu'à moitié juste ?)
  Avec `cost_fn = 100` et `defect_rate = 0.01`, un défaut raté a un coefficient de 1 (= 100 x 0.01) alors qu'un faux rejet a un coefficient de 0.99. Les deux erreurs coûtent presque autant, donc le seuil cherche un compromis dans la zone où bonnes et mauvaises pièces se chevauchent (il rejette encore 3 bonnes pièces), il n'est pas collé au max des bonnes pièces. C'est pour cela qu'il est proche de la moyenne des 20 seuils. Avoir plus d'images rend le seuil plus stable, pas forcément plus haut. Mon raisonnement aurait été juste avec `cost_fn = 10`, où les faux rejets dominent.
- Le piège de `threshold.json` :
  (Pourquoi ne pas citer son rappel de 0.857 et ses 7.3 % de faux rejets ? Quels chiffres citer à la place ?)
  Le seuil final est choisi et mesuré sur les mêmes 160 images : son rappel (0.857) et ses faux rejets (7.3 %) sont optimistes, comme la validation en séance 5. Les chiffres à citer sont ceux de reports/, mesurés sur des tests jamais vus : rappel 0.875 (0.797 à 0.983), faux rejets 14.1 % (0 à 28.6 %).

## La CI rouge
  (Qu'est-ce qui a cassé sur de3f4ac ? Comment l'éviter avant chaque commit ?)
  J'avais écrit `name +=f"..."` sans espace après `+=`. `ruff format --check` le refuse, ce qui a fait échouer la CI (corrigé dans e6cedbf). Pour éviter cela, soit faire `ruff format .` avant chaque commit, soit installer un hook pre-commit.

## Questions ouvertes
- L'export ONNX sort-il des scores bruts, dans les mêmes unités que le seuil ?
- `threshold.json` ne dit pas pour quel modèle ni quelle catégorie il a été calculé : faut-il l'ajouter ?
- Déploierais-tu PatchCore sur screw avec 12.5 % de défauts ratés et 14 % de faux rejets ?
- Faut-il ranger les *_results.json de la semaine 1 dans un sous-dossier de results/ ?





# Séance 7 : 16 et 17 novembre 2026, export ONNX

## Ce que contient le fichier ONNX
- Le graphe :
  (Que trace l'export ? Pourquoi exporter avec enable_normalization=False ? Que faire de pred_label ?)
  L'export trace ce que l'on appelle forward, càd le pre processing, le modèle puis le post processing. 
  La raison du `enable_normalization=False` est que les scores normalisés sont écrêtés dans [0, 1] : un gros défaut et un défaut moyen peuvent tous les deux valoir 1, également le seuil a été mis à 0.5, ce qui rend la notion de distance encore un peu plus compliqué. La raison principale est que le seuil est choisi sur un score brut, donc avec les scores entre 0 et 1, le modèle dirait que tout est sans anomalie.
  `pred_label` utilise le seuil d'anomalib (avec les scores normalisés), donc ça nous est pas utile. 
- La taille :
  (Ma prédiction, le calcul de la banque de mémoire, la taille réelle, d'où vient l'écart ?)
  327 680 vecteurs, 10% des vecteurs pour le coreset, 1536 float/vecteur, 4 o/float, 1 Mo = 1e6 o
  J'avais commencé par une erreur de compréhension et prédis un modèle de 0.13 Mo, ce qui n'est pas très réaliste, le problème venait de l'oublie qu'un vecteur n'est pas seulement un float de 4o mais 1536 float de 4o.
  Sans mon oublie, la prévision était de 201Mo et la taille réelle était de 301Mo, l'écart vient du modèle utilisé pour extraire les vecteurs d'une image (ResNet).

## Les pièges de l'export
- onnxscript :
  (Pourquoi l'extra train et pas serve ?)
  La partie export ne se fait que sur la machine, il utilise des librairies comme torch et onnxscript qui en est une dépendance. Alors que l'API dans Docker, ne fait que lire le fichier .onnx avec onnxruntime. Et serve est gardé léger exprès, sans torch, on laisse le plus lourd sur la machine avec train.
- Le fichier .data :
  (Pourquoi le move a cassé le modèle ? Pourquoi fusionner plutôt que déplacer deux fichiers ?)
  Pour pouvoir utiliser le modèle sous onnx, quand ce n'est pas fusionné, il faut les deux, sauf que le move ne déplacait que le graphe et pas le .data.
  Fusionner nous permet d'oublier la gestion des deux fichiers à la fois, et évite les oublis.
  Le nom du .data est écrit dans le graphe, donc renommer model.onnx casse le lien
- La taille de lot figée à 2 :
  (Pourquoi regarder les formes n'a pas suffi ? Pourquoi `dynamic_shapes=None` ?)
  Regarder les formes ne suffisait pas : le 2 était bien affiché, mais rien ne plante tant qu'on n'appelle pas le modèle. Seul un vrai appel avec une image (`Got: 1 Expected: 2`) a révélé le problème. L'API et le benchmark envoient une image à la fois, ils auraient planté. `dynamic_shapes=None` dit à l'exporteur qu'aucune dimension n'est dynamique : il trace avec un exemple `[1, 3, 256, 256]`, donc la taille de lot vaut 1 par construction, et non 2 par accident.
- L'entrée fixe en 256 :
  (Que se passe-t-il maintenant si on envoie une image de 1024 ? Pourquoi c'est mieux qu'une entrée dynamique ?)
  Mettre en autre chose que 256 causera une erreur.
  C'est mieux de mettre une entrée statique pour éviter des erreurs.
  Avant, une image de 1024 donnait un score faux de 8 points sans aucune erreur ; maintenant, elle plante tout de suite.

## Les scores : brut, mais identiques ?
- Ma prédiction :
  (Écart nul ?)
  Je ne connaissais pas les méthodes utilisées par anomalib donc je pensais qu'en utilisant les standards, l'écart serait probablement nul.
- Les quatre prétraitements :
  | Prétraitement | Écart max | Décisions changées |
  |---|---|---|
  | aucun (Resize du graphe) | 8.62 | 33 |
  | PIL uint8 | 2.20 | 3 |
  | torchvision float | 0.119 | 0 |
  | PIL "F" (retenu)| 0.119 | 0 |
- Pourquoi le Resize du graphe était faux :
  (Antialiasing : qu'est-ce que c'est, pourquoi ça compte sur une réduction de 1024 à 256 ?)
  En réduisant d'un facteur 4, chaque pixel de sortie représente 4 × 4 = 16 pixels d'origine : sans antialiasing, le bilinéaire n'en lit que 4 et ignore les 12 autres. Pour une réduction de 1.1, presque aucun pixel n'est ignoré, donc l'effet est faible. Les filets de la vis sont des motifs fins et répétés, exactement ce qui se transforme en faux motifs (crénelage). Résultat : 8.6 points d'écart et 33 décisions changées.
- Pourquoi PIL uint8 ne suffisait pas :
  (Arrondi, et pourquoi PatchCore y est sensible.)
  Le problème, c'est qu'il faut faire pareil qu'à l'entrainement pour obtenir les mêmes résultats, anomalib a redimensionné en float alors que PIL arrondit à l'entier.
  PatchCore y est sensible car son score est un maximum sur les patchs, il suffit qu'un seul patch bouge, les scores bougent nécessairement. PIL "F" utilise le même filtre, mais sans arrondi, et retrouve le résultat de torchvision. Donc la cause était l'arrondi.
- Les 0.12 restants :
  (Biais ou bruit ? D'où viennent-ils probablement ? Pourquoi c'est acceptable ?)
  Le 0.12 est du bruit, il provient probablement du traitement GPU car avec le pré traitement nous avions noté une différence d'environ 1e-5 ce qui le met hors de cause.
  Tant que les résultats ne différent pas, c'est acceptable, je parle ici des décisions/détections.
  Le problème serait qu'un score soit à 0.12 du seuil et avec le bruit, ça pourrait changer la décision.
- Le piège resize :
  (Pourquoi des chiffres identiques au millionième étaient un signal ?)
  C'était un signal, car ça impliquait qu'il n'y avait pas de modification, meme minime, car nous avons des scores qui sont plutôt précis donc ça se verait. Quand une modification ne change rien au chiffre près, vérifier d'abord qu'elle s'exécute vraiment.

## preprocess et IMAGE_SIZE
  (Pourquoi preprocess prend une image et pas un chemin ? Pourquoi dans inference.py ? Pourquoi 256 est une propriété du modèle et pas des images ?)
  La fonction `preprocess` prend plutot une image car l'API va nous envoyer une et pas un chemin, c'est donc plus logique. Séparer `load_image` et la partie de `preprocess` permet d'éviter d'avoir deux mêmes copies du code, de plus, ils ont deux objectifs différents, c'est donc aussi logique de les séparer. 
  Il est écrit dans `inference.py` car comme le dit son `preprocess` est une étape avant les traitements principaux, et va être principalement utilisé pour les images durant l'inférence, car dans train par exemple, on utilise anomalib et les datasets directement. Vu que la fonction aurait été la même que celle utilisé dans `inference.py`, on l'y a placé, aussi `inference.py` n'importe pas de lourdes librairies
  256 est une propriété du modèle entraîné : pendant le fit, toutes les images ont été réduites à 256, et la banque de mémoire contient des patchs vus à cette échelle. À une autre échelle, chaque patch couvre une autre zone de la vis, les caractéristiques changent, donc les distances et les scores aussi. La taille des images d'entrée (700, 900 ou 1024 selon la catégorie) n'a pas d'importance, puisqu'elles sont toutes ramenées à 256. Revers : un défaut de quelques pixels en 1024 peut disparaître en 256.

## Questions ouvertes
- threshold.json ne dit pas pour quel modèle ni quelle catégorie il a été calculé ;
- déploierais-tu PatchCore sur screw ?
- faut-il ranger les *_results.json de la semaine 1 ?
- AnomalyModel devrait-il lire la taille d'entrée directement dans le .onnx ?
- les 0.12 viennent-ils vraiment du TF32 ? (vérifiable en désactivant TF32 et en recalculant le cache.)





# Séance 8 : 25 au 27 novembre 2026, benchmark de latence CPU

## Mesurer une latence
- Pourquoi la médiane et le p95 plutôt que la moyenne :
  (Pourquoi le p95 compte-t-il plus que la moyenne pour une ligne de production ?)
  Sur une ligne, chaque pièce a un délai à respecter, fixé par la cadence. Une moyenne correcte peut cacher quelques inférences très lentes, et ce sont elles qui font rater le délai. Le p95 dit : 95 % des pièces sont traitées en moins de X ms. La médiane, elle, ne bouge presque pas avec une valeur aberrante : dans mon test, 9 mesures autour de 100 ms et une à 2000 ms donnent une médiane de 100 ms, une moyenne de 290 ms et un p95 de 1146 ms.
- La première inférence :
  (Pourquoi la première inférence est-elle beaucoup plus lente que les suivantes ?)
  Ce n'est pas le chargement du modèle, qui est fait avant, hors chronomètre. Au premier appel, la mémoire est allouée à la demande, les caches du CPU sont froids et le CPU n'a pas encore monté sa fréquence. D'où les 5 appels d'échauffement, non mesurés.
- `time_runs` et `summarize_latency` :
  (Que mesure chaque fonction ? Pourquoi chronométrer chaque appel séparément ?)
  `time_runs` fait l'échauffement, puis chronomètre chaque appel avec `time.perf_counter()` et renvoie les durées en ms. Chronométrer la boucle entière et diviser donnerait une moyenne, et on perdrait la distribution, donc le p95. `summarize_latency` renvoie le p5, la médiane, le p95, le p99 et le nombre de mesures, et lève une `ValueError` sur une liste vide (`np.median([])` renvoie `nan` sans erreur).
- Les pièges des tests :
  (Quelles erreurs ai-je faites dans les tests ?)
  - Une borne qui ne pouvait pas attraper son bug : l'échauffement dormait 200 ms et je vérifiais `max(times) < 300`. Un échauffement compté par erreur passait quand même. Passé à `< 100`.
  - Des tests qui plantaient (`max()` sur une liste vide) avant d'arriver à leur assertion. Un test doit échouer sur son assert : j'ai ajouté `assert len(times) == 5` avant.
  - `pytest.approx(89, 2)` : le deuxième argument est la tolérance relative, donc ±200 %, et le test acceptait presque tout. La vraie valeur était 89.2.
  - Le p99 du deuxième test : position 0.99 × 9 = 8.91, il faut interpoler avec 0.91 et pas avec 0.99. Le test a attrapé l'erreur, qui était dans le test lui-même.
- Combien de répétitions :
  (Sur combien de valeurs repose le p99 ?)
  Sur 100 mesures, le p95 dépend des 5 plus lentes et le p99 d'une seule. Avec 1000 mesures, deux passes donnent des p99 à 1~5 % près.

## Mes prédictions
  (Avant toute mesure. Comment prédire sans connaître les moteurs ?)
  Je ne connaissais pas les moteurs. La méthode : partir de mon estimation (backbone 0.1 s, recherche 0.515 s), se demander quelle partie chaque moteur accélère, et appliquer Amdahl. Accélérer une partie qui pèse 16 % ne peut pas faire gagner beaucoup au total.

  | # | Question | Prédiction | Mesure |
  |---|---|---|---|
  | 1 | PyTorch contre ORT | gain d'environ 1.02 (seul le coût de Python disparaît) | **1.47**, fausse |
  | 2 | OpenVINO contre ORT | entre 1.0 et 1.17 (plafond si le backbone tombait à 0) | **1.26**, fausse |
  | 3 | décodage + preprocess | 30 à 300 ms, soit 5 à 33 % | **54 ms**, 8 à 14 % selon le moteur : juste, mais fourchette large |
  | 4 | threads | 8 ; 16 pareil ou plus lent | médiane pareille, queue plus lente : juste |

## 8 ou 16 threads
  (L'hyperthreading aide-t-il ?)
  ORT, 1000 répétitions, deux passes dans l'ordre 8, 16, 16, 8 :

  | Threads | p5 | Médiane | p95 | p99 |
  |---|---|---|---|---|
  | 8 | 453 / 451 | 472 / 467 | 500 / 493 | 517 / 511 |
  | 16 | 408 / 410 | 480 / 474 | 597 / 609 | 674 / 696 |

  La médiane est la même. Le meilleur cas est environ 10 % plus rapide à 16 threads, mais le p99 est 35 % plus lent, et la dispersion 4 fois plus grande. Deux threads sur un cœur partagent les mêmes unités de calcul, et dès qu'un processus Windows prend un cœur logique, tout le calcul attend. Je garde 8 threads : sur une ligne, le prévisible compte plus que le meilleur cas.
- La dérive de la machine :
  (Peut-on comparer des mesures prises à des moments différents ?)
  Non. Avec le même code, la médiane à 8 threads est passée de 467 à 495 ms d'une série à l'autre (environ 6 %), à cause de la température, des programmes ouverts et de la fréquence du CPU. C'est du même ordre que les gains que je cherche à mesurer, donc les moteurs sont comparés dans la même exécution.

## Les trois moteurs
- ONNX Runtime :
  (intra-op, inter-op, quelles sorties demander ?)
  `intra_op_num_threads` est le nombre de threads à l'intérieur d'une opération : c'est celui qui compte. `inter_op_num_threads` vaut 1, car le graphe est une chaîne. Je demande les sorties par leur nom (`["pred_score", "anomaly_map"]`) : l'ordre de retour est celui de la demande, donc `outputs[0]` est toujours le score. C'est aussi ce que l'API calculera. La première fois, j'avais pris `outputs[2]` et affiché la carte au lieu du score.
- OpenVINO :
  (A-t-il vraiment utilisé les threads demandés ?)
  J'ai demandé 16 threads, il en a utilisé 8 sans hyperthreading : en mode LATENCY, il se limite aux cœurs physiques. Je l'ai vérifié avec `compiled.get_property(...)`. Donc toutes mes comparaisons à `--threads 16` opposaient ORT à 16 threads et OpenVINO à 8. À 8 threads, les deux en utilisent bien 8. Gain d'OpenVINO sur ORT : 1.12 à 1.14 lors d'une session précédente ; 1.26 en mesure finale en médiane, mais environ 1.0 au p99. Test d'ordre : avec OpenVINO mesuré en premier, 416 contre 473 ms, donc le gain ne vient pas de l'ordre.
- PyTorch :
  (Pourquoi `model.to("cpu")` ? Pourquoi `eval()` ? Pourquoi `torch.inference_mode()` ? Que fait `torch.from_numpy` ?)
  `to("cpu")`: Lightning remet le modèle sur CPU après fit, donc c'est une précaution. Avec un modèle sur GPU et une entrée sur CPU, PyTorch lève une erreur.
  `eval()` change le comportement de certaines couches :
   - BatchNorm utilise les statistiques fixes apprises à l'entraînement, au lieu de celles du batch courant. En mode train, avec un batch d'une seule image, la normalisation change et la sortie aussi (ici, anomalib met déjà le backbone en `eval()`).
   - Dropout est désactivé (aucun dans ResNet, mais c'est la règle générale).
   - Propre à anomalib : en mode train, `PatchcoreModel.forward` renvoie les embeddings qui servent à remplir la banque de mémoire, pas le score. Sans `eval()`, on n'aurait même pas eu de `pred_score`.
  `torch.inference_mode()` modifie la façon dont fonctionne Pytorch, il coupe l'autograd : PyTorch ne garde plus les résultats intermédiaires ni le graphe nécessaires au `backward()`, on gagne donc de la mémoire et un peu de temps. L'extraction des features est déjà sous `no_grad` dans anomalib, donc le gain est sûrement faible. Le gain n'est pas mesuré ici.
  `torch.from_numpy`, vu que torch a besoin d'un tensor, on est obligé de convertir l'entrée qui est une array numpy en tensor pytorch. Il est important de dire que la conversion ne crée aucune copie, les deux partagent le même espace mémoire, ça ne coûte donc rien.
- Le score sur trois moteurs :
  (Que dit le score de PyTorch sur CPU ?)
  ORT 28.590092, OpenVINO 28.590109, PyTorch sur CPU 28.5902, mais le cache calculé sur GPU donne 28.5533. Les trois moteurs sur CPU sont d'accord : l'écart vient du GPU, pas de l'export ONNX. Ça va dans le sens du TF32, sans le prouver.
- Le bug `openvivo` :
  (Pourquoi c'était le pire bug possible pour un benchmark ?)
  Une faute de frappe dans le `match` : `"openvino"` tombait dans `case _`, qui créait un runner ORT. `--engines openvino` aurait mesuré ORT sous le nom d'OpenVINO, sans erreur et avec des chiffres plausibles. Maintenant, `case _` lève une erreur au lieu de se rabattre en silence sur un autre moteur.

## Le profilage : pourquoi PyTorch est 1.44 fois plus lent
- Le découpage réel :
  (Mon hypothèse 84 % recherche / 16 % backbone était-elle juste ?)
  Dans PyTorch, la recherche prend 504 ms sur 665, soit 76 %. J'avais estimé 515 ms : presque exact. Le backbone pèse un peu plus que prévu.
- La norme de la banque de mémoire :
  (Que fait `pow` + `sum` sur `[32768, 1536]` ?)
  La distance se calcule avec ‖x − y‖² = ‖x‖² + ‖y‖² − 2·x·y. ‖y‖² ne dépend que de la banque de mémoire, qui est figée après l'entraînement, donc c'est le même résultat pour toutes les images. PyTorch le recalcule pourtant à chaque appel, et même deux fois : une fois pour les 1024 patchs, une fois pour chercher les voisins du patch le plus anormal. Ça fait 82 ms par image. ORT n'a aucun `Pow` sur `[32768, 1536]` : il l'a calculé une seule fois à la création de la session (précalcul des constantes).
- La matrice des distances :
  (Limitée par le calcul ou par la mémoire ? ORT fusionne-t-il ?)
  Chaque opération sur `[1024, 32768]` lit et écrit environ 268 Mo en environ 11 ms, soit environ 25 Go/s, le débit de la RAM. C'est donc la mémoire qui limite, pas le calcul. On pensait qu'ORT fusionnait ces opérations : c'est faux. Il a seulement intégré le × −2 au produit matriciel (`FusedMatMul`) et fait même le minimum en deux passes (`ReduceMin` + `ArgMin`). Sur cette partie, il est 20 ms plus lent que PyTorch. Hypothèse réfutée par le profileur.
- Le backbone :
  (Pourquoi les convolutions d'ORT sont-elles plus rapides ?)
  PyTorch : environ 168 ms (convolutions 135, batch norm 7, additions résiduelles environ 13, le reste environ 13). ORT : environ 97 ms. En inférence, la batch norm a des paramètres fixes, ORT l'intègre dans les poids de la convolution (encore un précalcul de constantes), et il fusionne la convolution avec l'addition et la ReLU qui suivent.
- Le bilan :

  | Partie | Gain d'ORT |
  |---|---|
  | norme de la banque de mémoire | +82 ms |
  | produits matriciels | +58 ms |
  | opérations sur la matrice des distances | −20 ms |
  | backbone | +70 ms |
  | **total** | **environ 190 ms**, l'écart mesuré |

  Ma prédiction 1 supposait que seul le coût de Python changeait. En fait, ORT gagne surtout en optimisant le graphe une fois pour toutes avant la première image. Ma première intuition (« ORT a un avantage sur le produit matriciel ») était en partie juste, mais je l'avais abandonnée faute de justification.

## Le prétraitement
  (Combien coûtent le décodage du PNG et le preprocess ? Quelle part du total ?)
  Mesuré avec time_runs sur `preprocess(Image.open(...))` : médiane 54 ms, p99 69 ms. Le décodage a bien lieu dans la mesure, au `convert("RGB")`, car `Image.open` ne lit que l'en-tête. Ça fait 8 % du total avec PyTorch, 11 % avec ORT et 14 % avec OpenVINO : plus le moteur est rapide, plus le preprocess pèse. Le PNG est dans le cache de Windows, donc la lecture du disque n'est pas mesurée, mais sur une ligne l'image arrive de la caméra, sans fichier.

## Résultats finaux
  (Les trois moteurs dans la même exécution, 8 threads, 1000 répétitions. Tableau dans reports/latency.md.)
  Deux passes dans l'ordre inverse : les médianes diffèrent de moins de 1 %, donc l'ordre ne joue pas. PyTorch 631 ms, ORT 428 ms, OpenVINO 339 ms en médiane. Gain contre PyTorch : 1.47 pour ORT et 1.86 pour OpenVINO. OpenVINO est le moins régulier (p95 / médiane = 1.28), mais il reste le plus rapide au p95. Au p99, ORT et OpenVINO gagnent chacun une passe. Je déploierais OpenVINO.
  Tout était plus rapide que lors des sessions précédentes, avec moins de programmes ouverts, et le gain d'OpenVINO sur ORT est passé de 1.13 à 1.26 : je n'ai pas trouvé pourquoi.

## Questions ouvertes
- pourquoi le produit matriciel d'ORT (MLAS) est-il plus rapide que celui de PyTorch sur cette forme ?
- anomalib recalcule ‖y‖² à chaque image : un précalcul dans le modèle ferait gagner 82 ms à PyTorch ;
- les 0.04 d'écart entre GPU et CPU viennent-ils vraiment du TF32 ? (désactiver le TF32 et recalculer le cache.)
- pourquoi le gain d'OpenVINO sur ORT varie-t-il entre 1.13 et 1.26 d'une session à l'autre ? (test contrôlé : un cœur occupé par `python -c "while True: pass"`)
- optimiser le preprocess (cv2.resize sur les 3 canaux) sans changer le score ?
- torch.compile : nécessite MSVC (cl.exe) sous Windows.





# Séance 9 : 4 décembre 2026, courbe recall/FRR

## La courbe
- Ce que c'est :
  (Qu'est-ce que la courbe recall en fonction du FRR ?)
  Chaque seuil candidat donne un point (FRR, recall). `operating_points` calculait déjà tous ces points pour le choix du seuil, il suffisait de les tracer. Recall = taux de vrais positifs, FRR = taux de faux positifs : c'est donc la courbe ROC, et son aire est l'AUROC.
- Pourquoi l'import de matplotlib dans `main()` :
  (Pourquoi pas en haut du fichier ?)
  matplotlib est dans l'extra `train`, mais la CI n'installe que `serve,dev`. Les tests importent `curve.py` : avec l'import en haut, ils planteraient sur la CI.

## Mes prédictions
  | # | Question | Prédiction | Mesure |
  |---|---|---|---|
  | 1 | aire | 0.96, la même mesure que l'AUROC | **0.96167**, exactement l'`image_AUROC` d'anomalib : juste |
  | 2 | forme | montée lente après FRR = 0 | trois phases (voir plus bas) : en partie juste |
  | 3 | seuil 32.20 | il faut payer 20 % de FRR pour passer de 0.857 à 0.987 de recall, donc avant le coude | au coude, à la fin de la montée rapide : juste |

- La forme :
  (Que montre la courbe ?)
  Trois phases. D'abord un saut vertical à recall 0.64 à FRR = 0 : 76 défauts sur 119 ont un score plus haut que toutes les bonnes vis. Ensuite une montée rapide jusqu'à 0.86 pour seulement 7 points de FRR. Enfin une montée lente, avec un plateau entre FRR 0.07 et 0.17. Ma prédiction parlait de l'après-0 : la montée rapide existe quand même, ça ne devient lent qu'après le seuil.

## Le bug du tri
  (Pourquoi trier sur FRR seul était faux ?)
  Plusieurs seuils donnent le même FRR avec des recalls différents. `sorted` garde l'ordre d'origine (seuils croissants), donc à FRR égal les recalls étaient décroissants : la courbe faisait des allers-retours verticaux et les trapèzes prenaient le mauvais recall. Sur `[1, 2, 3, 4]` avec labels `[0, 1, 0, 1]`, j'obtenais 0.625 au lieu de 0.75, et sur screw une aire fausse. Correction : trier sur `(FRR, recall)`, pour que les deux axes montent ensemble. Le test du cas mélangé et le test « la courbe ne redescend jamais » attrapent ce bug.

## Pourquoi le seuil est à cet endroit
  (Pourquoi le coût choisi place-t-il le seuil au coude ?)
  Avec 1 % de défauts et un coût de 100 contre 1 : un point de FRR coûte 0.99 × 1 ≈ 1, un point de recall rapporte 0.01 × 100 = 1. On baisse le seuil tant qu'un point de FRR achète plus d'un point de recall. Juste après 32.20, il faut 12 points de FRR pour 11 points de recall : la pente passe sous 1, on s'arrête. Le coût de la séance 5 se lit directement sur la courbe.
- La limite :
  (Le point vert est-il fiable ?)
  Non, il est optimiste : la courbe et le seuil viennent tous les deux des 160 images. Sur le split de test, c'était recall 0.875 et FRR 14 %.

## Questions ouvertes
- les 43 défauts qui ne passent pas au-dessus de toutes les bonnes vis : quels types de défauts ? (les heatmaps vont aider)
- la courbe varie-t-elle beaucoup avec la seed ? (une courbe par seed sur le même graphique)





# Séance 10 : 7 au 14 décembre 2026, heatmaps et cas d'échec

## Choisir les images
- Pourquoi la médiane par type pour les TP, et les extrêmes pour les FN et les FP ?
  Pour les TP, j'ai pris la médiane de chaque type plutôt que le meilleur score, car un meilleur score peut être très biaisé ou spécifique et n'est pas forcément représentatif de la performance du modèle. Pour les FN, FP et TN, je garde les extrêmes, car ils servent à comprendre les erreurs et la frontière.
- Pourquoi la médiane basse plutôt que `np.median` ?
  Prenons un exemple sans la médiane basse: le défaut d'un type a 4 TP, aux scores 15, 17, 20, 25. np.median renvoie 18.5. C'est un problème, car ça ne correspond à aucune des images de la figure (15, 17, 20, ou 25), il faut une vraie image pour afficher sa carte et son masque, pas seulement un score. La raison de ce problème est qu'il y a un nombre pair d'image, donc il n'y a pas une médiane directement, donc on doit prendre les deux valeurs au centre, et la médiane sera la moyenne de ces deux valeurs. C'est pour cela que l'on prend plutot la médiane basse, car cela correspond à une image.

## L'échelle de couleurs
- Pourquoi une échelle commune à toutes les cartes ?
  Avec une échelle par image, le rouge voudrait dire « le maximum de cette image » et non « anormal ». Une bonne pièce a toujours un maximum, donc elle aurait toujours une tache rouge, et on ne pourrait plus comparer les images entre elles. Avec une échelle commune, une même couleur veut dire la même valeur partout.
- Pourquoi la centrer sur le seuil, avec une marge relative plutôt que fixe ?
  J'ai plafonné l'échelle en me basant sur le seuil plutôt que sur un percentile. Le seuil est fixe et a un sens (c'est la décision), alors qu'un percentile change selon les images affichées. Une marge fixe serait dangereuse : elle aurait plus ou moins de sens selon la catégorie et son seuil. La marge est donc une fraction de l'écart entre le seuil et le minimum des cartes : vmax = seuil + 0.15 × (seuil − vmin).
- Pourquoi le pic de la carte est-il plus bas que le score ?
  Pour chaque patch, on prend la distance au patch le plus proche de la banque mémoire. Le score de l'image est le maximum de ces distances, calculé avant le flou. La carte, elle, passe ensuite par un flou gaussien, qui moyenne le pic avec ses voisins plus bas : son maximum est donc 1 à 2 points sous le score.

## Regarder ne suffit pas
- Qu'est-ce qu'on croyait voir sur thread_side et sur les FN ?
  En regardant simplement la figure, on se disait que thread_side était bon pour la mauvaise raison, car un point chaud était clairement visible au mauvais endroit, et que le modèle ne réagissait pas du tout sur les FN.
- Qu'est-ce que la mesure dans le masque a montré ?
  En mesurant le maximum de la carte à l'intérieur du masque : sur thread_side, il y avait aussi un point chaud au niveau du contour (33.1, au-dessus du seuil de 32.20), donc le modèle détectait bien l'anomalie, pour une bonne raison. Sur 3 FN sur 4, le pic de la carte est sur le défaut ou juste à côté : le modèle réagit, mais pas plus fort que sur une bonne pièce. Règle : une lecture à l'œil est une hypothèse, je la mesure avant de l'écrire.

## Ce que ça donnerait sur une vraie ligne
- Sur 10 000 pièces : défauts ratés, bonnes pièces rejetées, part de vrais défauts parmi les rejets ?
  Le test contient 119 défauts et 41 bonnes pièces, soit 74 % de défauts, alors qu'en production c'est plutôt 1 %. Sur 10 000 pièces avec nos mesures (recall 0.875, FRR 14.1 %) : environ 12 défauts ratés, environ 1 396 faux rejets, et environ 1 484 rejets dont seulement 5.9 % sont de vrais défauts.
- On me dit « 14 % de faux rejets, monte le seuil » : qu'est-ce que je réponds ?
  Monter le seuil ferait baisser le taux de faux rejets, mais augmenterait le nombre de défauts ratés. Le seuil actuel vient d'un choix de coûts : un défaut raté coûte 100 fois plus qu'un faux rejet, avec 1 % de défauts. Si un défaut raté coûte en réalité moins cher que ça, alors oui, il faut monter le seuil. Sinon, je proposerais plutôt un second contrôle des pièces rejetées, ou d'améliorer le modèle, par exemple sur le fond, qui cause au moins un faux positif.

## Questions ouvertes
- Recadrer ou masquer le fond réduit-il les faux positifs ?
- Le point chaud au centre de thread_side, hors défaut : faudrait-il plus de bonnes vis de ce genre dans la banque mémoire ?
- Quels types de défauts sont dans les 17 FN ? (compter par type dans le cache des scores)





# Séance 11 : 15 au 23 décembre 2026, AnomalyModel et inférence dans l'API

## Ce que fait AnomalyModel
- Le contrat :
  (Qu'attend l'API ?)
  `AnomalyModel(model_path)` charge le `.onnx` une seule fois. `predict(image: PIL.Image)` renvoie `(score, carte)` : le score brut (pas une probabilité, on le compare au seuil de `threshold.json`) et la carte d'anomalie de forme (256, 256). L'inférence passe par ONNX Runtime sur CPU, sans PyTorch : l'image Docker ne l'embarque pas, et ORT est 1.47 fois plus rapide que PyTorch sur CPU (médiane, 8 threads, reports/latency.md).
- Pourquoi ne pas utiliser `pred_label` :
  (Le modèle sort déjà un OK/KO, pourquoi l'ignorer ?)
  `pred_label` utilise le seuil d'anomalib. Ce seuil a fuité, puisqu'il a été choisi sur le jeu de test (`val_split_mode=same_as_test`, séance 2), et il maximise le F1 sans tenir compte des coûts. Mon seuil (32.20) vient de mon choix de coûts : 100 contre 1, avec 1 % de défauts. Une seule source de décision : le score brut comparé à `threshold.json`.
- La taille d'entrée :
  (`IMAGE_SIZE` ou la forme lue dans le `.onnx` ?)
  Je lis `session.get_inputs()[0].shape` : comme ça, on sait que la taille vient du modèle. La banque mémoire a été construite à cette échelle, alors que `IMAGE_SIZE` est une copie qui peut diverger si je réentraîne à une autre taille ou si `MODEL_PATH` pointe vers un autre `.onnx`. Piège : ONNX donne `(H, W)`, alors que `PIL.resize` attend `(W, H)`. Sur screw, H = W = 256, donc aucun test ne verrait l'inversion. Je dépaquette les deux valeurs et je les remets dans le bon ordre, avec un commentaire.
- Le nombre de threads :
  (Faut-il garder 8 threads en dur ?)
  Non, car c'était spécifique à ma machine. Sur Cloud Run, le conteneur aura peut-être 1 ou 2 vCPU. `n_threads: int | None = None` : avec `None`, ORT choisit, sinon on le fixe au déploiement. Piège en conteneur : ORT peut voir tous les cœurs de l'hôte et lancer trop de threads.
- Une image d'une autre taille :
  (Que se passe-t-il si l'image envoyée à l'API n'a pas la même taille ?)
  Une image envoyée qui n'est pas de la même taille passe par un resize dans le preprocessing (qui prend la taille de l'input du modèle), donc peu importe la taille de l'entrée, le prétraitement fera un resize et adaptera l'image. Mais c'est aussi un problème car pour une forme différente, l'image s'étire, les patchs qui seront donc généré seront nécessairement différents que ceux de la banque mémoire, donc des scores pas fiables, probablement trop hauts.

## Les tests
- La tolérance :
  (Pourquoi `abs=1e-3`, et pas l'égalité exacte ni 1e-6 ?)
  Même moteur et même nombre de threads : le score est identique au dernier chiffre. Mais avec un autre ORT, un autre CPU ou d'autres threads, l'ordre des additions change, et le bruit est de l'ordre de 1e-5 (ORT 28.590092 contre OpenVINO 28.590109). La tolérance doit être au-dessus, sinon le test échoue sans bug. Elle doit aussi être bien en dessous des vrais bugs de la séance 7 : redimensionnement en uint8 (+2.2) et absence d'antialiasing (+8.6). 1e-3 sépare les deux.
- Pourquoi `float` et pas `np.float32` :
  (Pourquoi vérifier que le score est un `float` Python ?)
  La raison de pourquoi l'on veut float (de python) et pas de numpy, c'est tout simplement car JSON ne sait que traiter (sérialiser) les types Python de base donc lui passer du numpy causerait directement une erreur.
- La fixture :
  (Pourquoi `@pytest.fixture(scope="module")` plutôt qu'un modèle créé en haut du fichier ?)
  Un modèle en haut du fichier serait chargé (301 Mo) dès la collecte, même si aucun test d'inférence n'est sélectionné, et une erreur de chargement deviendrait une erreur de collecte. La fixture est appelée la première fois qu'un test la demande, par le nom de son paramètre, puis partagée par tous les tests du fichier. Mon erreur : j'avais oublié le paramètre `model` dans les tests. Python a alors trouvé la fonction fixture elle-même : `'FixtureFunctionDefinition' object has no attribute 'predict'`.
- Le test en niveaux de gris qui ne testait rien :
  (Pourquoi mon premier test « grayscale » ne servait à rien ?)
  Les images de screw sont déjà en niveaux de gris (mode `L`). `.convert("L")` ne changeait rien, et le test était une copie du premier : c'est le premier test qui couvre déjà le cas gris. Le cas jamais testé, c'était une image RGB. Le nouveau test convertit en RGB : trois canaux identiques, donc le même score attendu.

## L'API en vrai
- Mes prédictions :
  | Grandeur | Prédiction | Mesure |
  |---|---|---|
  | score | ~28.59 | 28.590091, identique au test : juste |
  | décision | « 0 » | `"OK"` (28.59 < 32.20) : bonne idée, mauvais format, l'API renvoie `"OK"`/`"KO"` |
  | latence | ~450 ms | 547 à 610 ms sur 4 requêtes : trop bas |
- Ce que mesure `latency_ms` :
  (Que contient le chronomètre de `api.py` ?)
  Seulement `predict` : décodage PNG (`Image.open` est paresseux, le décodage a lieu au `convert` de `preprocess`), prétraitement et ORT. Ni l'upload, ni HTTP, ni le JSON : `latency_ms` ne peut donc pas mesurer le coût du serveur. Pour le trajet complet, il faudrait `curl.exe -w "%{time_total}"`.
- Le premier appel :
  (Pourquoi la 1ʳᵉ requête n'était-elle pas plus lente ?)
  La 1er requete n'est pas plus lente, car le chargement du modèle est fait à part, il n'est donc pas pris en compte dans le chronomètre.
  Le premier client attend le chargement et la création de la session, et `latency_ms` le cache. En production, on charge le modèle au démarrage du serveur et on fait une inférence de warmup avant d'accepter les requêtes.

## L'enquête sur les +100 ms
- Les hypothèses :
  (Pourquoi 600 ms au lieu des 480 attendues ?)
  Trois hypothèses : les threads (`None` contre 8 dans le benchmark), la charge de la machine, le serveur (route `async` dans uvicorn). Ma prédiction : ni les threads ni le serveur, environ 560 ms pour les deux réglages de threads.
- Le test qui tranche :
  (Comment séparer les hypothèses ?)
  `notebooks/api_latency.py` chronomètre `predict` sans HTTP, avec l'image en mémoire comme dans l'API (`io.BytesIO`), le modèle chargé une seule fois, 5 passages de warmup et 100 mesures, dans les deux ordres. Tout est mesuré le même jour (23/12) :
  | Mesure | Médiane |
  |---|---|
  | `predict`, threads par défaut | 545.0 / 543.6 ms |
  | `predict`, 8 threads | 548.8 / 538.1 ms |
  | benchmark : ORT 463.4 + prétraitement 63.3 | 526.7 ms |
  | API, 30 requêtes (`latency_ms`) | 531.0 ms (515 à 558, un pic à 623) |
- La conclusion :
  (D'où venait l'écart ?)
  Les threads ne changent rien : 4 à 6 ms d'écart, et le sens s'inverse avec l'ordre. L'API ne coûte rien de plus que `predict`. L'écart venait de la référence : 480 ms était le meilleur jour du benchmark (ORT 428 ms), alors qu'ORT valait entre 465 et 473 ms les autres jours. Ma machine varie d'environ 8 % d'un jour à l'autre, et 4 requêtes ne suffisent pas. Ma prédiction était juste. Règle : je ne compare que des mesures prises dans la même session.

## Questions ouvertes
- Que coûte le serveur (upload, HTTP, JSON) ? Mesurer avec `curl.exe -w "%{time_total}"`.
- D'où viennent les ~17 ms entre `predict` (544) et la somme du benchmark (527) ? Hypothèse : de nouveaux tableaux alloués à chaque appel.
- Sur Cloud Run, avec 1 ou 2 vCPU, quelle latence ? Combien de threads ORT voit-il ?
- Charger le modèle au démarrage de l'API (et faire une inférence de warmup) plutôt qu'à la première requête ?
- Refuser les images non carrées (erreur 400) ?