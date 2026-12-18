# It's a miiiii! Ta voix seule

<img src="packaging/logo.svg" alt="It's a miiiii!" width="360">

*[English version](README.md)*

**It's a miiiii!** est un micro virtuel gratuit pour Windows 10 et 11 (64 bits). Il se place entre ton vrai
micro et tes applis (Discord, Teams, OBS, jeux...). Seule ta voix passe. Le son de tes enceintes, les
bruits de fond et, si tu veux, la voix des autres sont coupés.

<img src="packaging/screenshots-fr.png" alt="Momo bouche fermée, avec les filtres ouverts, et avec tous les panneaux ouverts" width="100%">

## Installer

1. **Installe le câble virtuel (une seule fois).** L'appli envoie son son dans VB-CABLE, un
   câble audio virtuel gratuit de VB-Audio. Télécharge-le sur <https://vb-audio.com/Cable/>,
   décompresse-le, clic droit sur `VBCABLE_Setup_x64.exe` > *Exécuter en tant qu'administrateur* >
   *Install Driver*, puis redémarre Windows.
2. **Télécharge `itsamiiiii.exe`** depuis la [dernière version](../../releases/latest) et lance-le.
   Il n'y a rien d'autre à installer. Windows SmartScreen peut signaler un éditeur inconnu, parce que
   l'appli n'est pas signée : clique sur *Informations complémentaires* > *Exécuter quand même*.
3. **Dans tes applis (Discord, Teams, OBS, jeux...), choisis « CABLE Output » comme micro.** Garde tes enceintes
   ou ton casque habituels en sortie.

L'appli vit dans la zone de notification de la barre des tâches. Clique sur son icône pour rouvrir le
panneau.

## Utiliser

- **Le panneau, c'est Momo.** Ses dents sont les onglets : clique sur l'une d'elles et sa bouche s'ouvre
  sur les réglages. Ses oreilles se dressent quand ta voix passe, il dort en pause, et il a la bouche
  scotchée quand le micro est coupé.
- **Appareils :** choisis ton micro et tes enceintes. Bouche fermée, Momo te rappelle quel micro choisir
  dans tes applis.
- **Annulation d'écho des enceintes :** retire le son des enceintes que le micro capte.
- **Filtre de voix :** coupe tout ce qui n'est pas de la parole (clavier, ventilateur, porte...).
- **Seulement les voix enregistrées :** coupe aussi la voix des autres. Enregistre d'abord ta voix : dans
  *Voix*, clique sur *Enregistrer ma voix...* et lis le texte à voix haute pendant environ 2 minutes.
- **Plusieurs personnes :** jusqu'à 8 voix peuvent être enregistrées, chacune avec son nom. Un bouton à
  côté du nom la laisse passer ou la coupe, et un témoin s'allume quand le micro la reconnaît.
- **Améliorer la reconnaissance** (menu *...* d'une voix) **:** entraîne le détecteur sur cette voix, sur ton ordinateur, en environ
  15 minutes. Une coche à côté du nom montre que c'est fait. **La première fois, il faut une connexion internet** : l'appli télécharge environ
  650 Mo (Python, PyTorch et un paquet de voix d'exemple). Ensuite, tout fonctionne hors ligne.
- **Avancé :** réseau anti-écho résiduel, avance, lancement au démarrage de Windows, langue
  (anglais / français), licences.

## Vie privée

Tout se passe sur ton ordinateur. Ta voix n'est jamais envoyée nulle part. Les seuls téléchargements
sont VB-CABLE (que tu installes toi-même) et, quand tu cliques sur *Améliorer la reconnaissance*, les
outils d'entraînement et le paquet de voix d'exemple, depuis GitHub et PyPI.

- Réglages et profil de voix : `%APPDATA%\noiseCanceller`
- Outils d'entraînement : `%LOCALAPPDATA%\noiseCanceller` (environ 1,5 Go une fois installés)

Pour tout supprimer, efface `itsamiiiii.exe` et ces deux dossiers, en décochant d'abord *Lancer au
démarrage de Windows* si tu l'avais coché.

## Fonctionnement

Le son est traité par trames de 10 ms à 48 kHz, en Rust :

1. **Annulation d'écho :** AEC3 de WebRTC (via la crate `sonora`), suivi d'un petit réseau de neurones
   entraîné pour l'appli, qui retire l'écho résiduel et la réverbération.
2. **Filtre de voix :** Silero VAD décide toutes les 10 ms si quelqu'un parle, avec une petite avance
   pour ne pas couper le début des mots.
3. **Seulement ta voix :** un modèle de reconnaissance du locuteur (CAM++) compare chaque instant à ta
   voix. Après *Améliorer la reconnaissance*, une version de ce modèle affinée sur ta voix prend le
   relais.

## Compiler

Prérequis : Rust (stable, chaîne MSVC) sous Windows.

```powershell
cd app
cargo build --release          # app\target\release\itsamiiiii.exe
```

Pour une version à distribuer (CRT statique, chemins de compilation masqués) : `tools\build-release.ps1`.

Organisation du dépôt : voir la [version anglaise](README.md#build-from-source).

## Licence

It's a miiiii! est publié sous [licence MIT](LICENSE). Il utilise des modèles, données et bibliothèques
tiers sous leurs propres licences : voir [packaging/LICENCES.txt](packaging/LICENCES.txt) et
[packaging/THIRD-PARTY-RUST.txt](packaging/THIRD-PARTY-RUST.txt). Les bruits d'exemple du paquet
d'affinage (ESC-50) sont réservés à un usage non commercial.
