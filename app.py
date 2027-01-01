
import streamlit as st
import tensorflow as tf
import pickle
import re
import html
import numpy as np

from tensorflow.keras.preprocessing.sequence import pad_sequences

# =====================================
# 1. CONFIGURATION DE LA PAGE
# =====================================

st.set_page_config(
    page_title="Autocomplétion Wolof",
    page_icon="🌍",
    layout="centered"
)

# =====================================
# 2. STYLE CSS
# =====================================

st.markdown("""
<style>
    .stApp {
        background-color: #f7faf8;
    }

    .main-title {
        text-align: center;
        color: #087443;
        font-size: 38px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 16px;
        margin-bottom: 30px;
    }

    .section-title {
        color: #087443;
        font-size: 22px;
        font-weight: 700;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    .suggestion-card {
        background: white;
        border-left: 5px solid #087443;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 3px 12px rgba(0,0,0,0.05);
    }

    .suggestion-word {
        color: #087443;
        font-size: 20px;
        font-weight: 700;
    }

    .suggestion-probability {
        color: #64748b;
        font-size: 14px;
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 13px;
        margin-top: 40px;
        padding: 20px;
    }

    div.stButton > button {
        background-color: #087443;
        color: white;
        border-radius: 10px;
        border: none;
        font-weight: 600;
        padding: 10px 20px;
    }

    div.stButton > button:hover {
        background-color: #065c36;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# =====================================
# 3. CHARGEMENT DES FICHIERS DEPUIS HUGGING FACE
# =====================================

from huggingface_hub import hf_hub_download

REPO_ID = "aicha-max/autocompletion-wolof-lstm"

@st.cache_resource
def charger_modele():
    chemin_modele = hf_hub_download(
        repo_id=REPO_ID,
        filename="modele_autocompletion_wolof.keras"
    )

    return tf.keras.models.load_model(
        chemin_modele,
        compile=False
    )

@st.cache_resource
def charger_tokenizer():
    chemin_tokenizer = hf_hub_download(
        repo_id=REPO_ID,
        filename="tokenizer_wolof.pkl"
    )

    with open(chemin_tokenizer, "rb") as fichier:
        return pickle.load(fichier)

@st.cache_resource
def charger_parametres():
    chemin_parametres = hf_hub_download(
        repo_id=REPO_ID,
        filename="parametres_wolof.pkl"
    )

    with open(chemin_parametres, "rb") as fichier:
        return pickle.load(fichier)

model = charger_modele()
tokenizer = charger_tokenizer()
parametres = charger_parametres()

max_sequence_length = parametres["max_sequence_length"]

# =====================================
# 4. NETTOYAGE DU TEXTE
# =====================================

def nettoyer_texte(texte):
    if not isinstance(texte, str):
        return ""

    texte = html.unescape(texte)
    texte = texte.lower()
    texte = re.sub(r"https?://\S+|www\.\S+", " ", texte)
    texte = re.sub(r"@\w+", " ", texte)
    texte = re.sub(r"#", "", texte)
    texte = texte.replace("’", "'")
    texte = re.sub(r"[^\w\s']", " ", texte)
    texte = re.sub(r"\s+", " ", texte).strip()

    return texte

# =====================================
# 5. PREDICTION DES MOTS
# =====================================

def predire_mots_suivants(texte, top_n=5):

    texte = nettoyer_texte(texte)

    sequence = tokenizer.texts_to_sequences([texte])[0]

    if not sequence:
        return []

    sequence = pad_sequences(
        [sequence],
        maxlen=max_sequence_length - 1,
        padding="pre",
        truncating="pre"
    )

    predictions = model.predict(sequence, verbose=0)[0]

    top_ids = np.argsort(predictions)[::-1]

    resultats = []

    for mot_id in top_ids:
        mot = tokenizer.index_word.get(mot_id)

        if mot is not None and mot_id != 1:
            resultats.append((mot, float(predictions[mot_id])))

        if len(resultats) == top_n:
            break

    return resultats

# =====================================
# 6. INTERFACE UTILISATEUR
# =====================================

st.markdown(
    '<div class="main-title">🌍 Autocomplétion en Wolof</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Découvrez les prochains mots grâce à notre intelligence artificielle.'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-title">✍️ Saisissez votre phrase</div>',
    unsafe_allow_html=True
)

def effacer_saisie():
    st.session_state.phrase_wolof = ""

if "phrase_wolof" not in st.session_state:
    st.session_state.phrase_wolof = ""

phrase = st.text_input(
    "Votre phrase en wolof",
    placeholder="Exemple : Nanga def",
    key="phrase_wolof",
    label_visibility="collapsed"
)

col1, col2 = st.columns([3, 1])

with col1:
    lancer = st.button(
        "✨ Proposer des mots",
        use_container_width=True
    )

with col2:
    st.button(
        "Effacer",
        on_click=effacer_saisie,
        use_container_width=True
    )

# =====================================
# 7. AFFICHAGE DES SUGGESTIONS
# =====================================

if lancer:

    if phrase.strip():

        suggestions = predire_mots_suivants(phrase)

        if suggestions:

            st.markdown(
                '<div class="section-title">💡 Suggestions de mots</div>',
                unsafe_allow_html=True
            )

            for i, (mot, probabilite) in enumerate(
                suggestions, start=1
            ):

                st.markdown(
                    f"""
                    <div class="suggestion-card">
                        <span class="suggestion-word">
                            {i}. {html.escape(mot)}
                        </span>
                        <br>
                        <span class="suggestion-probability">
                            Probabilité : {probabilite * 100:.2f} %
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.progress(min(probabilite, 1.0))

        else:
            st.warning(
                "Aucun mot connu dans cette phrase."
            )

    else:
        st.warning(
            "Veuillez saisir une phrase en wolof."
        )

# =====================================
# 8. PIED DE PAGE
# =====================================

st.markdown("""
<div class="footer">
    Projet Deep Learning | Modèle LSTM<br>
    Système d'autocomplétion de texte en wolof
</div>
""", unsafe_allow_html=True)
