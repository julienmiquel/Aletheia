# Rapport sur l'impact et l'implémentation du tatouage numérique (Watermarking) de textes générés par IA

## 1. Impact de la solution de watermarking sur la détection de contenu généré

D'après les communications récentes (comme l'article d'Anthropic sur le tatouage de Claude) et les recherches académiques connexes (ex: SynthID-Text de Google DeepMind), l'introduction du tatouage numérique (watermarking) modifie fondamentalement le paradigme de la détection de textes générés par IA.

### Passage d'une approche probabiliste (post-hoc) à une approche déterministe (provenance)
Jusqu'à présent, la détection s'appuyait sur des méthodes statistiques (post-hoc) analysant la perplexité, la "burstiness" ou des marqueurs stylistiques (les "tells" de l'IA). Ces méthodes ont de plus en plus de mal à différencier un texte humain d'un texte généré par des modèles avancés (comme Claude 3 ou Gemini 3 Pro) optimisés pour imiter le comportement humain.

Le watermarking introduit une **authentification basée sur la provenance**. Au lieu d'analyser a posteriori la distribution des mots, la détection vérifie la présence d'un signal algorithmique inséré *au moment de la génération*. Cela permet d'obtenir un score de certitude mathématique (via un z-score) plutôt qu'une simple heuristique.

### Limites et nuances
Bien que puissant, le watermarking présente des caractéristiques spécifiques :
- **Transparence pour l'utilisateur** : Le tatouage ne dégrade pas la qualité ou le sens du texte généré. Les mots choisis restent logiques, mais la source d'aléatoire pour les choisir est biaisée de manière cryptographique.
- **Dépendance à la longueur et à l'entropie** : Le signal nécessite des choix (de l'entropie) pour exister. Sur des textes très courts, factuels (ex: code informatique) ou fortement contraints, le tatouage est moins efficace car le modèle n'a pas la liberté de choisir des synonymes alternatifs.
- **Résistance à la modification** : Le tatouage résiste aux légères modifications, mais une réécriture complète du texte peut détruire le signal.
- **Preuve d'implication, pas de création absolue** : La détection d'un tatouage prouve qu'un modèle spécifique a été impliqué dans la génération ou la modification du texte, mais ne peut pas toujours différencier une génération complète d'une relecture/correction lourde.

---

## 2. Implémentation indépendante du Watermarking

Pour implémenter de manière indépendante une solution de watermarking, on s'appuie généralement sur l'algorithme KGW (Kirchenbauer et al.) et des bibliothèques open-source comme `markllm`.

### Le principe de base (Algorithme KGW)
L'idée est de modifier légèrement la distribution de probabilité lors de la prédiction du prochain mot (token) par le modèle de langage (LLM) :
1. **Partitionnement du vocabulaire** : À chaque étape de génération, le vocabulaire entier du modèle est divisé aléatoirement (pseudo-aléatoire) en une liste "Verte" et une liste "Rouge".
2. **Génération de la graine (Seed)** : La répartition dépend d'une clé secrète et d'un hachage des tokens précédents (le contexte).
3. **Biais (Logit Biasing)** : On augmente artificiellement la probabilité des mots de la liste Verte. Le modèle est donc forcé de choisir plus souvent des mots "Verts".

### La détection
Pour vérifier si un texte est généré, le détecteur (qui possède la clé secrète) :
1. Re-calcule les listes Vertes/Rouges pour chaque mot du texte analysé.
2. Compte la proportion de mots appartenant à la liste Verte.
3. Calcule un score statistique (z-score). Un texte naturel devrait avoir environ 50% de mots Verts. Si un texte présente une densité anormalement élevée (ex: 90%), on peut affirmer avec quasi-certitude qu'il a été tatoué par l'algorithme.

### Outils recommandés
L'utilisation de la bibliothèque Python `markllm` permet de standardiser cette approche pour générer et détecter ces signaux, en s'interfaçant directement avec des modèles Hugging Face (via `transformers`).