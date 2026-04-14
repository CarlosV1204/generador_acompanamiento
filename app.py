
import os
import glob
import math
import time
import copy
import shutil
import zipfile
import subprocess
import urllib.request
from datetime import datetime, timezone
import json, hashlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import streamlit as st
import librosa
import librosa.display
import soundfile as sf
from scipy.signal import butter, lfilter
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import note_seq
from note_seq import midi_io, sequences_lib, NoteSequence
from note_seq.protobuf import music_pb2


# ==========================================================
# CONFIGURACIÓN
# ==========================================================

# Ruta raíz en Google Drive
BASE_USER_FOLDER = "/content/drive/MyDrive/ProyectoPI/Archivos/Usuarios"
os.makedirs(BASE_USER_FOLDER, exist_ok=True)

def get_user_history(username):
    """Retorna una lista de archivos que estén directamente en la carpeta del usuario."""
    user_folder = os.path.join(BASE_USER_FOLDER, username)
    if not os.path.exists(user_folder):
        return []
    # Solo lista archivos, ignora carpetas de proyectos aquí
    return [
        f for f in os.listdir(user_folder)
        if os.path.isfile(os.path.join(user_folder, f))
    ]

def get_user_folder(username):
    folder = os.path.join(BASE_USER_FOLDER, username)
    os.makedirs(folder, exist_ok=True)
    return folder


def get_user_projects(username):
    user_folder = get_user_folder(username)
    return [
        d for d in os.listdir(user_folder)
        if os.path.isdir(os.path.join(user_folder, d))
    ]

def create_project(username, project_name):
    project_folder = os.path.join(get_user_folder(username), project_name)
    os.makedirs(project_folder, exist_ok=True)
    return project_folder

def save_file_for_project(username, project_name, filename, data_bytes):
    """
    Se guarda archivos en la ruta:
    /content/drive/MyDrive/ProyectoPI/Archivos/Usuarios/<username>/<proyecto>/<filename>
    """
    project_folder = os.path.join(BASE_USER_FOLDER, username, project_name)
    os.makedirs(project_folder, exist_ok=True)
    final_path = os.path.join(project_folder, filename)

    with open(final_path, "wb") as f:
        f.write(data_bytes)
    return final_path

def get_project_files(username, project_name):
    project_folder = os.path.join(get_user_folder(username), project_name)
    if not os.path.exists(project_folder):
        return []
    return [
        os.path.join(project_folder, f)
        for f in os.listdir(project_folder)
        if os.path.isfile(os.path.join(project_folder, f))
    ]

def delete_project_file(username, project_name, filename):
    path = os.path.join(BASE_USER_FOLDER, username, project_name, filename)
    if os.path.exists(path):
        os.remove(path)
        return True
    return False

def rename_project(username, old_name, new_name):
    user_folder = get_user_folder(username)
    old_path = os.path.join(user_folder, old_name)
    new_path = os.path.join(user_folder, new_name)
    if os.path.exists(new_path):
        return False
    os.rename(old_path, new_path)
    return True

def export_project_as_zip(username, project_name):
    user_folder = get_user_folder(username)
    project_folder = os.path.join(user_folder, project_name)
    zip_path = os.path.join(user_folder, f"{project_name}.zip")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(project_folder):
            for file in files:
                full_path = os.path.join(root, file)
                # Mantener estructura interna limpia en el ZIP
                arcname = os.path.relpath(full_path, start=user_folder)
                zipf.write(full_path, arcname)
    return zip_path



USERS_DB = "/content/drive/MyDrive/ProyectoPI/Archivos/Usuarios/users.json"

def load_users():
    if not os.path.exists(USERS_DB):
        return {}

    try:
        with open(USERS_DB, "r") as f:
            return json.load(f)
    except Exception:
        return {}

def save_users(users):
    with open(USERS_DB, "w") as f:
        json.dump(users, f, indent=2)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, password):
    # Normalizar usuario
    username = username.strip().lower()

    if not username or not password:
        return False, "El Usuario y contraseña son obligatorios"

    if len(password) < 6:
        return False, "La contraseña debe tener al menos 6 caracteres"

    users = load_users()

    if username in users:
        return False, "El usuario ya existe"

    users[username] = {
        "password": hash_password(password),
        "created": datetime.now(timezone.utc).isoformat()
    }

    try:
        save_users(users)

        # creacion de la carpeta del usuario
        user_folder = os.path.join(BASE_USER_FOLDER, username)
        os.makedirs(user_folder, exist_ok=True)

    except Exception as e:
        return False, f"Error al registrar usuario: {e}"

    return True, "Usuario registrado con exito"


def authenticate_user(username, password):
    users = load_users()
    if username not in users:
        return False
    return users[username]["password"] == hash_password(password)


# ==========================================================
# INTERFAZ PRINCIPAL (STREAMLIT)
# ==========================================================

st.set_page_config(
    page_title="Generador Musical con IA",
    layout="wide",
)

st.title("Generador Musical con Inteligencia Artificial Generativa")
st.caption("Proyecto Terminal - Ingeniería en Computación | Autor: José Carlos Vázquez Gualberto")
st.markdown("---")

# ----------------------------------------------------------
# Bloque de LOGIN / REGISTRO
# ----------------------------------------------------------
st.sidebar.header("Login")

auth_mode = st.sidebar.radio("Modo", ["Iniciar sesión", "Registrarse"])

username_input = st.sidebar.text_input("Usuario")
password_input = st.sidebar.text_input("Contraseña", type="password")

if auth_mode == "Registrarse":
    if st.sidebar.button("Crear cuenta"):
        if not username_input or not password_input:
            st.sidebar.error("Completa todos los campos")
        else:
            ok, msg = register_user(username_input, password_input)

            if ok:
                #Logueo automático después del registro
                st.session_state["authenticated"] = True
                st.session_state["username"] = username_input.strip().lower()
                st.sidebar.success(msg)
                st.rerun()
            else:
                st.sidebar.error(msg)


else:  # Login
    if st.sidebar.button("Entrar"):
        if authenticate_user(username_input, password_input):
            st.session_state["authenticated"] = True
            st.session_state["username"] = username_input
            st.rerun()
        else:
            st.sidebar.error("Usuario o contraseña incorrectos")

# Bloqueo si no está autenticado
if not st.session_state.get("authenticated", False):
    st.warning("Inicia sesión para continuar")
    st.stop()

username = st.session_state["username"]
st.sidebar.success(f"Sesión activa: **{username}**")


if st.sidebar.button("Cerrar sesión"):
    st.session_state.pop("authenticated", None)
    st.session_state.pop("username", None)
    st.session_state.pop("current_project", None)
    st.rerun()


# ----------------------------------------------------------
# GESTOR DE PROYECTOS
# ----------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("Proyectos")

# Listar proyectos existentes
projects = get_user_projects(username)

# Formulario para crear nuevo proyecto
with st.sidebar.form("new_project_form", clear_on_submit=True):
    new_project_name = st.text_input("Nuevo proyecto:", placeholder="Nombre de la canción")
    if st.form_submit_button(" Crear"):
        if new_project_name.strip():
            create_project(username, new_project_name.strip())
            st.rerun()
        else:
            st.error("El nombre no puede estar vacío.")

# Selector de proyecto activo
if projects:
    current_project = st.sidebar.selectbox("Proyecto activo:", projects)
    st.session_state['current_project'] = current_project
else:
    st.sidebar.warning("Crea un proyecto para empezar.")
    st.stop()

# ----------------------------------------------------------
# HERRAMIENTAS DE PROYECTO
# ----------------------------------------------------------
with st.sidebar.expander("Herramientas del Proyecto"):
    # Renombrar
    new_name_val = st.text_input("Nuevo nombre:", key="rename_val")
    if st.button("Renombrar Proyecto"):
        if new_name_val.strip() and rename_project(username, current_project, new_name_val.strip()):
            st.rerun()
        else:
            st.error("Error al renombrar.")

    st.markdown("---")

    # Exportar ZIP
    if st.button("Generar ZIP del Proyecto"):
        zip_file = export_project_as_zip(username, current_project)
        with open(zip_file, "rb") as z:
            st.download_button(
                label="⬇ Descargar todo (.zip)",
                data=z.read(),
                file_name=f"{current_project}.zip",
                mime="application/zip"
            )

# ----------------------------------------------------------
# EXPLORADOR DE ARCHIVOS dentro del (SIDEBAR)
# ----------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader(f" Archivos en `{current_project}`")

project_files = get_project_files(username, current_project)

if not project_files:
    st.sidebar.info("No hay archivos en este proyecto.")
else:
    for path in project_files:
        fname = os.path.basename(path)
        col_file, col_del = st.sidebar.columns([3, 1])

        with col_file:
            with open(path, "rb") as f:
                st.download_button(
                    label=f"⬇ {fname}",
                    data=f.read(),
                    file_name=fname,
                    key=f"dl_{fname}"
                )

        with col_del:
            if st.button("🗑️", key=f"del_{fname}"):
                delete_project_file(username, current_project, fname)
                st.rerun()



# ==========================================================
# Subida de archivo de audio
# ==========================================================
st.title("Subida de archivo de audio")
uploaded_file = st.file_uploader("Sube tu archivo (.mp3 o .wav)", type=["mp3", "wav"], key="input_file_user")


INPUT_AUDIO_FILE = None
if uploaded_file:
    user_folder = "uploads"
    os.makedirs(user_folder, exist_ok=True)
    INPUT_AUDIO_FILE = os.path.join(user_folder, uploaded_file.name)
    with open(INPUT_AUDIO_FILE, "wb") as f:
        f.write(uploaded_file.read())
    st.success(f"Archivo guardado: {INPUT_AUDIO_FILE}")
else:
    st.info("Sube un archivo para continuar")
    st.stop()

# ==========================================================
# Configuración SoundFont
# ==========================================================
st.header("Configuración de SoundFont")
# Configuración SoundFont (no descargar)
SF2_PATH = "/content/drive/MyDrive/ProyectoPI/Archivos/Fluid/Arachno SoundFont - Version 1.0.sf2"
if os.path.exists(SF2_PATH):
    st.success(f"SoundFont encontrado: {SF2_PATH}")
else:
    st.error("No se encontró el archivo .sf2. Verifica la ruta en tu Drive.")
    st.stop()


# ==========================================================
# Separación de voz e instrumental (Demucs)
# ==========================================================


st.header("Separación de voz e instrumental")

if INPUT_AUDIO_FILE:
    inst_folder = "demucs_output"
    os.makedirs(inst_folder, exist_ok=True)

    # Detectar ejecutable de Demucs
    DEMUCS_PATH = shutil.which("demucs")
    if DEMUCS_PATH is None:
        DEMUCS_PATH = "/root/.local/bin/demucs"

    if not os.path.exists(DEMUCS_PATH):
        st.error("No se encontró Demucs. probar con  'pip install demucs' antes de continuar.")
        st.stop()

    try:
        # Ejecutar Demucs
        subprocess.run([DEMUCS_PATH, "--two-stems=vocals", INPUT_AUDIO_FILE, "-o", inst_folder],
                       check=True)

        base_name = os.path.splitext(os.path.basename(INPUT_AUDIO_FILE))[0]
        inst_path = os.path.join(inst_folder, "htdemucs", base_name, "no_vocals.wav")
        voice_path = os.path.join(inst_folder, "htdemucs", base_name, "vocals.wav")

        # Mostrar resultados
        if os.path.exists(inst_path):
            st.success(f"Instrumental: {inst_path}")
            st.audio(inst_path)
        else:
            st.warning("No se generó el archivo instrumental.")

        if os.path.exists(voice_path):
            st.success(f"Voz aislada: {voice_path}")
            st.audio(voice_path)
        else:
            st.warning("No se generó el archivo de voz.")


        INPUT_AUDIO_FILE = inst_path if os.path.exists(inst_path) else INPUT_AUDIO_FILE


        if st.session_state.get("current_project"):
            try:
                if os.path.exists(inst_path):
                    with open(inst_path, "rb") as f:
                        save_file_for_project(username, current_project, "no_vocals.wav", f.read())
                
                if os.path.exists(voice_path):
                    with open(voice_path, "rb") as f:
                        save_file_for_project(username, current_project, "vocals.wav", f.read())
                
                st.toast(f"Pistas guardadas en: {current_project}")
            except Exception as e:
                st.error(f"Error al persistir pistas: {e}")

    except subprocess.CalledProcessError as e:
        st.error(f"Error ejecutando Demucs: {e}")

# ==========================================================
# Bloque del Procesamiento y la detección de acordes
# ==========================================================
st.header("Procesamiento de audio y extracción de notas")

TARGET_SR = 16000
HOP_LENGTH = 512
FRAME_LENGTH = 1024
MIN_NOTE_DURATION = 0.05
DEFAULT_BPM = 78.12

# Cargar audio
y, sr = librosa.load(INPUT_AUDIO_FILE, sr=TARGET_SR, mono=True)
DUR = librosa.get_duration(y=y, sr=sr)
st.write(f"Duración del audio: {DUR:.2f} s")

# Extracción F0 con PYIN
f0, voiced_flag, _ = librosa.pyin(
    y,
    fmin=librosa.note_to_hz('C2'),
    fmax=librosa.note_to_hz('C7'),
    sr=sr,
    hop_length=HOP_LENGTH,
    frame_length=FRAME_LENGTH
)

# Convertir a notas MIDI (0 si no hay pitch detectado)
midi_notes = np.where(np.isnan(f0), 0, librosa.hz_to_midi(f0))
times = librosa.times_like(f0, sr=sr, hop_length=HOP_LENGTH)

# Detectar tempo
try:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr, onset_envelope=onset_env)
    # Asegurar que sea un float
    tempo = float(np.mean(tempo)) if isinstance(tempo, np.ndarray) else float(tempo)
except:
    tempo = DEFAULT_BPM

st.write(f"Tempo detectado: {tempo:.2f} BPM")

# Construcción de NoteSequence
sequence = NoteSequence()
sequence.total_time = DUR
sequence.tempos.add().qpm = tempo

current_start_time = 0.0
current_pitch = -1
for i in range(len(times)):
    rounded_pitch = int(np.round(midi_notes[i])) if voiced_flag[i] else -1
    current_time_step = times[i]
    if rounded_pitch != current_pitch:
        if current_pitch != -1 and (current_time_step - current_start_time) >= MIN_NOTE_DURATION:
            n = sequence.notes.add()
            n.pitch = current_pitch
            n.start_time = current_start_time
            n.end_time = current_time_step
            n.velocity = 100
            n.instrument = 24
        current_pitch = rounded_pitch
        current_start_time = current_time_step

# Añadir la última nota si corresponde
if current_pitch != -1 and (sequence.total_time - current_start_time) >= MIN_NOTE_DURATION:
    n = sequence.notes.add()
    n.pitch = current_pitch
    n.start_time = current_start_time
    n.end_time = sequence.total_time
    n.velocity = 100
    n.instrument = 24

st.write(f"Notas totales generadas: {len(sequence.notes)}")

# ==========================================================
# Gráficas: Piano Roll y Chromagram
# ==========================================================
st.subheader("Piano Roll")
fig, ax = plt.subplots(figsize=(12,6))
for n in sequence.notes:
    ax.plot([n.start_time, n.end_time], [n.pitch, n.pitch], color='purple')
ax.set_xlabel("Tiempo (s)")
ax.set_ylabel("Pitch (MIDI)")
st.pyplot(fig)

st.subheader("Chromagram CQT")
chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP_LENGTH)
fig2, ax2 = plt.subplots(figsize=(12,4))
img = librosa.display.specshow(chroma, x_axis='time', y_axis='chroma', cmap='coolwarm', ax=ax2)
fig2.colorbar(img, ax=ax2)
st.pyplot(fig2)



st.header(" Generacion de la Maqueta Definitiva + RNN incremental")

# ==========================================================
# CONFIG
# ==========================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.write(f"Device: {DEVICE}")

MODEL_DIR = "/content/drive/MyDrive/ProyectoPI/Archivos/modelos"
DATA_MIDI_DIR = "/content/drive/MyDrive/ProyectoPI/Archivos/midis"
AUTOGEN_MIDI_DIR = os.path.join(DATA_MIDI_DIR, "autogen")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_MIDI_DIR, exist_ok=True)
os.makedirs(AUTOGEN_MIDI_DIR, exist_ok=True)

EMB = 256
HID = 256
LAYERS = 2
SEQ_LEN = 128
BATCH = 16
EPOCHS = 6
LR = 1e-3
TRAIN_RNN = True
ADD_SELF_TO_DATASET = True
REPLAY_RATIO = 0.5
MIN_NOTE_DURATION = 0.05

# ==========================================================
# SANITIZERS, limpieza musical para hacer sonar un poco mejor el acompañamiento generado
# ==========================================================
def sanitize_notes(ns, max_dur=2.5, min_dur=0.07):
    clean = note_seq.NoteSequence()
    for t in ns.tempos:
        clean.tempos.add().CopyFrom(t)
    for n in ns.notes:
        s = float(max(0.0, n.start_time))
        e = float(n.end_time)
        if e < s:
            e = s + min_dur
        dur = e - s
        if dur > max_dur:
            e = s + max_dur
        if dur < min_dur:
            e = s + min_dur
        nn = clean.notes.add()
        nn.CopyFrom(n)
        nn.start_time = s
        nn.end_time = e
    clean.total_time = max((n.end_time for n in clean.notes), default=0.0)
    return clean

def rule_filter(ns, max_valid_pitch=76, max_note_dur=1.2, min_start_time=0.0):
    kept = note_seq.NoteSequence()
    kept.tempos.extend(ns.tempos)
    removed = 0
    for n in ns.notes:
        if n.start_time < min_start_time or n.pitch > max_valid_pitch or n.pitch < 24 or (n.end_time - n.start_time) > max_note_dur:
            removed += 1
            continue
        nn = kept.notes.add()
        nn.CopyFrom(n)
    kept.total_time = max((n.end_time for n in kept.notes), default=0.0)
    return kept, removed

def remove_dense_clusters(ns, window_s=1.0, max_notes_in_window=16, pitch_low=65, pitch_high=108):
    notes = sorted(ns.notes, key=lambda x: x.start_time)
    if not notes:
        return ns, 0
    times = [n.start_time for n in notes]
    removed = 0
    to_keep = [True]*len(notes)
    i = 0
    while i < len(notes):
        t0 = times[i]
        j = i
        count = 0
        idxs = []
        while j < len(notes) and notes[j].start_time < t0 + window_s:
            if pitch_low <= notes[j].pitch <= pitch_high:
                count += 1
                idxs.append(j)
            j += 1
        if count > max_notes_in_window:
            for k in idxs:
                to_keep[k] = False
                removed += 1
            i = j
        else:
            i += 1
    out = note_seq.NoteSequence()
    out.tempos.extend(ns.tempos)
    for keep, n in zip(to_keep, notes):
        if keep:
            out.notes.add().CopyFrom(n)
    out.total_time = max((n.end_time for n in out.notes), default=0.0)
    return out, removed

def merge_close_notes(ns, gap_thresh=0.06, max_gap_merge=0.2):
    notes = sorted(ns.notes, key=lambda x: (x.pitch, x.start_time))
    out = note_seq.NoteSequence()
    out.tempos.extend(ns.tempos)
    i = 0
    while i < len(notes):
        cur = notes[i]
        s, e, pitch = cur.start_time, cur.end_time, cur.pitch
        j = i + 1
        while j < len(notes) and notes[j].pitch == pitch and notes[j].start_time - e <= gap_thresh:
            e = max(e, notes[j].end_time)
            j += 1
        while j < len(notes) and notes[j].pitch == pitch and notes[j].start_time - e <= max_gap_merge:
            if (notes[j].end_time - s) <= 2.5:
                e = max(e, notes[j].end_time)
                j += 1
            else:
                break
        nn = out.notes.add()
        nn.CopyFrom(cur)
        nn.start_time = float(s)
        nn.end_time = float(e)
        i = j
    out.total_time = max((n.end_time for n in out.notes), default=0.0)
    return out

# ==========================================================
# VALIDACIÓN DE BLOQUE DE DETECCIÓN DE ACORDES COMPLETA
# ==========================================================
if "sequence" not in globals():
    st.error("No se encontró `sequence`. Ejecuta Bloque de deteccion de acordess.")
    st.stop()

st.write("Notas originales:", len(sequence.notes))

sequence, removed = rule_filter(sequence, max_valid_pitch=76, max_note_dur=1.2, min_start_time=2.0)
sequence, cl_removed = remove_dense_clusters(sequence)
sequence = sequences_lib.quantize_note_sequence(sequence, steps_per_quarter=4)
sequence = sanitize_notes(sequence, max_dur=2.0, min_dur=MIN_NOTE_DURATION)
sequence = merge_close_notes(sequence, gap_thresh=0.05, max_gap_merge=0.18)

# ==========================================================
# MELODIA BASE
# ==========================================================
melodia_base = note_seq.NoteSequence()
melodia_base.MergeFrom(sequence)

for n in melodia_base.notes:
    n.instrument = 0
    n.program = 24
    n.velocity = 100
    if n.end_time - n.start_time < MIN_NOTE_DURATION:
        n.end_time = n.start_time + MIN_NOTE_DURATION

bpm = melodia_base.tempos[0].qpm if melodia_base.tempos else 120
beat_duration = 60.0 / bpm
total_time = melodia_base.total_time
bar_duration = beat_duration * 4

# ==========================================================
# CUERDAS
# ==========================================================
cuerdas = note_seq.NoteSequence()
for i, n in enumerate(melodia_base.notes):
    if i % 2 == 0:
        new_note = cuerdas.notes.add()
        new_note.pitch = min(n.pitch + 12, 108)
        new_note.start_time = math.floor(n.start_time / beat_duration) * beat_duration
        new_note.end_time = max(n.end_time, new_note.start_time + beat_duration)
        new_note.velocity = 80
        new_note.instrument = 1
        new_note.program = 40
cuerdas = sanitize_notes(cuerdas, max_dur=total_time, min_dur=0.05)

# ==========================================================
# BAJO
# ==========================================================
bajo = note_seq.NoteSequence()
for i, n in enumerate(melodia_base.notes):
    if i % 3 == 0:
        b = bajo.notes.add()
        b.pitch = max(n.pitch - 24, 36)
        b.start_time = math.floor(n.start_time / beat_duration) * beat_duration
        b.end_time = b.start_time + beat_duration * 1.5
        b.velocity = 105
        b.instrument = 2
        b.program = 32
bajo = sanitize_notes(bajo, max_dur=total_time, min_dur=0.05)

# ==========================================================
# BATERÍA
# ==========================================================
BATERIA_OPCION = "normal"
percusiones = note_seq.NoteSequence()
hh_sub = 1.0 if BATERIA_OPCION=="lenta" else (0.25 if BATERIA_OPCION=="rapida" else 0.5)

t = 0.0
while t < total_time:
    beat = int((t % bar_duration) / beat_duration)
    if beat in [0,2]:
        k = percusiones.notes.add(); k.pitch = 36; k.start_time = t; k.end_time = t+0.20; k.velocity=115; k.is_drum=True; k.instrument=9
    if beat in [1,3]:
        s = percusiones.notes.add(); s.pitch = 38; s.start_time = t; s.end_time = t+0.20; s.velocity=105; k.is_drum=True; k.instrument=9
    t += beat_duration

t = 0.0
while t < total_time:
    hh = percusiones.notes.add(); hh.pitch = 42; hh.start_time = t; hh.end_time = t+0.05; hh.velocity=80; hh.is_drum=True; hh.instrument=9
    t += beat_duration * hh_sub

# ==========================================================
# ENSAMBLE FINAL
# ==========================================================
maqueta_final = note_seq.NoteSequence()
maqueta_final.tempos.add().qpm = bpm
for seqn in [melodia_base, bajo, cuerdas, percusiones]:
    for n in seqn.notes:
        maqueta_final.notes.add().CopyFrom(n)
maqueta_final = sanitize_notes(maqueta_final, max_dur=total_time+1, min_dur=MIN_NOTE_DURATION)
maqueta_final.total_time = max(n.end_time for n in maqueta_final.notes)
st.write("Maqueta final preparada:", len(maqueta_final.notes))

# ==========================================================
# PIANO ROLL
# ==========================================================
st.subheader("🎹 Piano Roll Maqueta Final")
def plot_pianoroll(ns):
    fig, ax = plt.subplots(figsize=(16,5))
    cmap = {0:"purple", 1:"blue", 2:"green", 9:"orange"}
    for n in ns.notes:
        col = cmap.get(n.instrument, "black")
        rect = patches.Rectangle((n.start_time, n.pitch),
                                 max(0.01, n.end_time-n.start_time),
                                 0.9, facecolor=col, edgecolor=col, alpha=0.8)
        ax.add_patch(rect)
    ax.set_xlim(0, ns.total_time)
    ax.set_ylim(20,108)
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Pitch (MIDI)")
    return fig

st.pyplot(plot_pianoroll(maqueta_final))

# ==========================================================
# GUARDAR AUTOGEN PARA RNN
# ==========================================================
ts = int(time.time())
auto_midi_path = os.path.join(AUTOGEN_MIDI_DIR, f"maqueta_autogen_{ts}.mid")
if "maqueta_final" not in globals():
    st.error("Error: No existe la maqueta_final. Primero genera la maqueta antes de mezclar.")
    st.stop()
note_seq.midi_io.note_sequence_to_midi_file(maqueta_final, auto_midi_path)
st.write("Guardado:", auto_midi_path)

# ==========================================================
# RNN y dataset incremental (Bloque 15)
# ==========================================================
st.subheader("RNN incremental para acompañamiento")

# -----------------------------------------------------
# 9) Utilities: NoteSequence <-> Pianoroll
# -----------------------------------------------------
def ns_to_pianoframe(ns, steps_per_quarter=4, seq_len=SEQ_LEN):
    q = sequences_lib.quantize_note_sequence(ns, steps_per_quarter=steps_per_quarter)
    n_steps = max(1, int(math.ceil(q.total_time * steps_per_quarter)))
    pr = np.zeros((n_steps, 128), dtype=np.float32)
    for n in q.notes:
        s = int(round(n.start_time * steps_per_quarter))
        e = int(round(n.end_time * steps_per_quarter))
        s = max(0, min(n_steps-1, s))
        e = max(s+1, min(n_steps, e))
        pr[s:e, n.pitch] = 1.0
    if n_steps >= seq_len:
        pr = pr[:seq_len]
    else:
        pad = np.zeros((seq_len - n_steps, 128), dtype=np.float32)
        pr = np.vstack([pr, pad])
    return pr

class MidiFrameDataset(Dataset):
    def __init__(self, midi_files, steps_per_quarter=4, seq_len=SEQ_LEN):
        X=[]
        for m in sorted(midi_files):
            try:
                ns = note_seq.midi_io.midi_file_to_note_sequence(m)
                pr = ns_to_pianoframe(ns, steps_per_quarter=steps_per_quarter, seq_len=seq_len)
                X.append(pr)
            except Exception:
                continue
        self.X = np.stack(X) if len(X)>0 else np.zeros((0,seq_len,128), dtype=np.float32)
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, i):
        return self.X[i]

# -----------------------------------------------------
# 10) Modelo LSTM
# -----------------------------------------------------
class AccompanimentLSTM(nn.Module):
    def __init__(self, input_dim=128, emb=EMB, hid=HID, n_layers=LAYERS):
        super().__init__()
        self.lin_in = nn.Linear(input_dim, emb)
        self.lstm = nn.LSTM(input_size=emb, hidden_size=hid, num_layers=n_layers, batch_first=True, dropout=0.1)
        self.lin_out = nn.Linear(hid, input_dim)
        self.act = nn.Sigmoid()
    def forward(self, x):
        b,t,d = x.shape
        h = self.lin_in(x)
        out,_ = self.lstm(h)
        out = self.lin_out(out)
        return self.act(out)

# -----------------------------------------------------
# 11) Preparar dataset
# -----------------------------------------------------
midi_files_existing = sorted(glob.glob(os.path.join(DATA_MIDI_DIR, "**/*.mid"), recursive=True) +
                             glob.glob(os.path.join(DATA_MIDI_DIR, "**/*.midi"), recursive=True))
midi_files_to_use = midi_files_existing.copy()
if ADD_SELF_TO_DATASET:
    midi_files_to_use.append(auto_midi_path)

st.write(f"MIDIs totales para dataset: {len(midi_files_to_use)}")
dataset = MidiFrameDataset(midi_files_to_use)
if len(dataset) == 0:
    st.warning("No hay MIDIs válidos para entrenar el RNN. Se saltará el entrenamiento.")
else:
    st.success(f"Dataset preparado. Ejemplos: {len(dataset)}")

# -----------------------------------------------------
# 12) Entrenamiento incremental
# -----------------------------------------------------
model_path_checkpoint = os.path.join(MODEL_DIR, "accompaniment_lstm.pth")
model = AccompanimentLSTM().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.BCELoss()

if os.path.exists(model_path_checkpoint):
    try:
        model.load_state_dict(torch.load(model_path_checkpoint, map_location=DEVICE))
        st.success(f"✔ Checkpoint RNN cargado desde: {model_path_checkpoint}")
    except Exception as e:
        st.error(f"⚠ No se pudo cargar checkpoint: {e}")

def train_incremental(model, dataset, epochs=EPOCHS, batch_size=BATCH):
    if len(dataset) == 0:
        return
    X = dataset.X
    N = X.shape[0]
    model.train()
    for epoch in range(epochs):
        perm = np.random.permutation(N)
        total_loss = 0.0; steps = 0
        for i in range(0, N, batch_size):
            idxs = perm[i:i+batch_size]
            xb = torch.tensor(X[idxs], dtype=torch.float32).to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, xb)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            steps += 1
        avg = total_loss/steps if steps>0 else 0.0
        st.write(f"RNN Train epoch {epoch+1}/{epochs}  loss={avg:.5f}")
    try:
        torch.save(model.state_dict(), model_path_checkpoint)
        st.success(f"✔ Checkpoint RNN guardado en: {model_path_checkpoint}")
    except Exception as e:
        st.error(f"⚠ Error guardando checkpoint RNN: {e}")

if TRAIN_RNN and len(dataset) > 0:
    st.info(" Iniciando fine-tune incremental del RNN...")
    train_incremental(model, dataset)
else:
    st.info("Entrenamiento RNN omitido.")

# -----------------------------------------------------
# 13) Generación RNN
# -----------------------------------------------------
def rnn_generate_from_melody(melodia_ns, threshold=0.4):
    model.eval()
    spq = 4
    pr = ns_to_pianoframe(melodia_ns, steps_per_quarter=spq, seq_len=SEQ_LEN)
    with torch.no_grad():
        inp = torch.tensor(pr, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        pred = model(inp).squeeze(0).cpu().numpy()
    bin_pr = (pred > threshold).astype(np.int32)
    ns_out = note_seq.NoteSequence()
    beat_dur = 60.0 / (melodia_ns.tempos[0].qpm if melodia_ns.tempos else 120)
    for t in range(bin_pr.shape[0]):
        active = np.where(bin_pr[t, :])[0]
        if len(active) == 0:
            continue
        bass_cands = active[(active >= 36) & (active <= 52)]
        if len(bass_cands) > 0:
            p = int(np.min(bass_cands))
            nb = ns_out.notes.add()
            nb.pitch = p
            nb.start_time = t / spq
            nb.end_time = nb.start_time + beat_dur * 1.5
            nb.velocity = 110; nb.instrument = 2; nb.program = 32
        string_cands = active[(active >= 55) & (active <= 88)]
        for p in string_cands[:3]:
            nsn = ns_out.notes.add()
            nsn.pitch = int(min(108, p + 12))
            nsn.start_time = t / spq
            nsn.end_time = nsn.start_time + beat_dur * 2.0
            nsn.velocity = 78; nsn.instrument = 1; nsn.program = 40
    ns_out.total_time = melodia_ns.total_time
    ns_out.tempos.add().qpm = melodia_ns.tempos[0].qpm if melodia_ns.tempos else 120
    ns_out = sanitize_notes(ns_out, max_dur=total_time, min_dur=MIN_NOTE_DURATION)
    return ns_out

try:
    accompanying_from_rnn = rnn_generate_from_melody(melodia_base, threshold=0.38)
    existing_keys = {(round(n.start_time,4), n.pitch, n.instrument) for n in maqueta_final.notes}
    added = 0
    for n in accompanying_from_rnn.notes:
        k = (round(n.start_time,4), n.pitch, n.instrument)
        if k not in existing_keys:
            maqueta_final.notes.add().CopyFrom(n)
            added += 1
    if added>0:
        maqueta_final.total_time = max(maqueta_final.total_time, accompanying_from_rnn.total_time)
        st.success(f"Acompañamiento RNN integrado: añadidas {added} notas")
    else:
        st.info("Acompañamiento RNN no añadió notas nuevas.")
except Exception as e:
    st.error(f"Omitido paso RNN_generate (error): {e}")


st.header("Configuración de instrumentos y mezcla")
st.markdown("Selecciona instrumentos y ajusta niveles **antes de generar el audio**.")

use_drums = st.checkbox(" Batería", True)
use_bass = st.checkbox(" Bajo", True)
use_guit = st.checkbox(" Melodía / Guitarra", True)
use_strings = st.checkbox(" Cuerdas", False)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Volumen")
    gain_melodia = st.slider(" Melodía", 0.0, 2.0, 0.9) if use_guit else 0.0
    gain_bajo = st.slider(" Bajo", 0.0, 2.0, 0.8) if use_bass else 0.0
    gain_cuerdas = st.slider(" Cuerdas", 0.0, 2.0, 0.7) if use_strings else 0.0
    gain_bateria = st.slider(" Batería", 0.0, 2.0, 1.0) if use_drums else 0.0

with col2:
    st.subheader("Paneo")
    pan_melodia = st.slider(" Melodía", -1.0, 1.0, 0.0) if use_guit else 0.0
    pan_bajo = st.slider(" Bajo", -1.0, 1.0, -0.3) if use_bass else 0.0
    pan_cuerdas = st.slider(" Cuerdas", -1.0, 1.0, 0.3) if use_strings else 0.0
    pan_bateria = st.slider(" Batería", -1.0, 1.0, 0.0) if use_drums else 0.0


st.subheader("🌫 Reverb global")
reverb_mix = st.slider("Cantidad de reverb", 0.0, 1.0, 0.15)

MIX_CONFIG = {
    "melodia": {"enabled": use_guit, "gain": gain_melodia, "pan": pan_melodia},
    "bajo": {"enabled": use_bass, "gain": gain_bajo, "pan": pan_bajo},
    "cuerdas": {"enabled": use_strings, "gain": gain_cuerdas, "pan": pan_cuerdas},
    "bateria": {"enabled": use_drums, "gain": gain_bateria, "pan": pan_bateria},
    "reverb": reverb_mix
}

# ======================================
# Estado de control de generación
# ======================================
if "activar_mezcla" not in st.session_state:
    st.session_state.activar_mezcla = False

st.markdown("---")

# ==========================================================
# BOTÓN ÚNICO PARA GENERAR
# ==========================================================
if st.button("▶ Generar pistas con esta configuración"):
    st.session_state.activar_mezcla = True

# Si aún no se presiona, NO continuar
if not st.session_state.activar_mezcla:
    st.info("Configura los instrumentos y presiona **Generar pistas**.")
    st.stop()

# ==========================================================
# BLOQUES 16–19 de la notebook :
# ==========================================================
st.success(" Parámetros confirmados. Generando y mezclando el audio...")


# ---------------------------------------------------------
# Rutas y configuración general
# ---------------------------------------------------------
OUTPUT_DIR = "/content/drive/MyDrive/ProyectoPI/Archivos/resultados"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SF2_PATH = "/usr/share/sounds/sf2/GeneralUser_GS.sf2"
if not os.path.exists(SF2_PATH):
    try:
        os.makedirs(os.path.dirname(SF2_PATH), exist_ok=True)
        urllib.request.urlretrieve(
            "https://schristiancollins.com/generaluser/GeneralUser_GS.sf2",
            SF2_PATH
        )
    except Exception:
        st.warning(f"No se pudo descargar SoundFont. Revisa {SF2_PATH}.")

# ---------------------------------------------------------
# Bloque para Exportación de pistas
# ---------------------------------------------------------
can_export = True
try:
    midi_path = os.path.join(OUTPUT_DIR, "maqueta_final.mid")
    midi_io.note_sequence_to_midi_file(maqueta_final, midi_path)
    st.success(f"Archivo MIDI guardado en: {midi_path}")
except Exception as e:
    st.error(f"No se pudo guardar el MIDI: {e}")
    can_export = False

def filter_instrument(seq, instrument_id=None, drums=False):
    new_seq = music_pb2.NoteSequence()
    for n in seq.notes:
        if drums and getattr(n, "is_drum", False):
            new_seq.notes.add().CopyFrom(n)
        elif not drums and n.instrument == instrument_id:
            new_seq.notes.add().CopyFrom(n)
    if seq.tempos:
        new_seq.tempos.add().qpm = seq.tempos[0].qpm
    new_seq.total_time = seq.total_time
    return new_seq

def export_instrument(seq, name):
    if not can_export:
        return False, "Exportación deshabilitada (fluidsynth no disponible)."
    midi_p = os.path.join(OUTPUT_DIR, f"{name}.mid")
    wav_p = os.path.join(OUTPUT_DIR, f"{name}.wav")
    try:
        midi_io.note_sequence_to_midi_file(seq, midi_p)
    except Exception as e:
        return False, f"Error guardando MIDI temporal: {e}"
    try:
        subprocess.run(
            ["fluidsynth", "-ni", SF2_PATH, midi_p, "-F", wav_p, "-r", "44100"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        return True, wav_p
    except Exception as e:
        return False, str(e)

st.info("Exportando pistas individualmente...")
export_results = {
    "melodia_guitarra": export_instrument(filter_instrument(maqueta_final, 24), "melodia_guitarra"),
    "bajo_acustico": export_instrument(filter_instrument(maqueta_final, 32), "bajo_acustico"),
    "cuerdas_violines": export_instrument(filter_instrument(maqueta_final, 40), "cuerdas_violines"),
    "bateria": export_instrument(filter_instrument(maqueta_final, drums=True), "bateria")
}

all_ok = True
for name, (ok, info) in export_results.items():
    if ok:
        st.success(f"🎧 {name} exportado como WAV: {info}")
    else:
        all_ok = False
        st.error(f"No se pudo exportar {name}: {info}")

if all_ok:
    st.success(" Todas las pistas exportadas correctamente con FluidSynth 🎶")
else:
    st.warning("Algunas pistas no se pudieron exportar. Revisa errores arriba.")



# ---------------------------------------------------------
# Bloque 17: Mezcla y masterización
# ---------------------------------------------------------
st.header(" Mezcla y masterización automática de pistas")

sr_ref = 44100
mix_L = np.zeros(1)
mix_R = np.zeros(1)

tracks = {
    "melodia": os.path.join(OUTPUT_DIR, "melodia_guitarra.wav"),
    "bajo": os.path.join(OUTPUT_DIR, "bajo_acustico.wav"),
    "cuerdas": os.path.join(OUTPUT_DIR, "cuerdas_violines.wav"),
    "bateria": os.path.join(OUTPUT_DIR, "bateria.wav")
}

FINAL_MIX_PATH = os.path.join(OUTPUT_DIR, "mix_final.wav")

def apply_pan(signal, pan):
    left = np.cos((pan + 1) * np.pi / 4) * signal
    right = np.sin((pan + 1) * np.pi / 4) * signal
    return left, right

# -------------------------------
# MEZCLA
# -------------------------------
for name, path in tracks.items():

    # Instrumentos desactivados por el usuario
    if not MIX_CONFIG[name]["enabled"]:
        st.info(f"⏭ {name} omitida por configuración.")
        continue

    if not os.path.exists(path):
        st.warning(f" Pista faltante: {name}")
        continue

    st.write(f" Procesando pista: {name}")

    # Cargar audio
    y, sr = librosa.load(path, sr=sr_ref, mono=True)

    gain = MIX_CONFIG[name]["gain"]
    pan = MIX_CONFIG[name]["pan"]

    # Ganancia
    y *= gain

    # Paneo
    left, right = apply_pan(y, pan)

    # Ajuste de longitudes
    if len(left) > len(mix_L):
        mix_L = np.pad(mix_L, (0, len(left) - len(mix_L)))
        mix_R = np.pad(mix_R, (0, len(right) - len(mix_R)))

    if len(left) < len(mix_L):
        left = np.pad(left, (0, len(mix_L) - len(left)))
        right = np.pad(right, (0, len(mix_R) - len(right)))

    mix_L += left
    mix_R += right

# -------------------------------
# REVERB GLOBAL
# -------------------------------
def apply_reverb(signal, amount=0.15):
    if amount <= 0:
        return signal

    delay = int(0.03 * sr_ref)  # 30 ms
    decay = amount
    out = np.copy(signal)

    for i in range(delay, len(signal)):
        out[i] += decay * signal[i - delay]

    return out

reverb_amount = MIX_CONFIG["reverb"]
mix_L = apply_reverb(mix_L, reverb_amount)
mix_R = apply_reverb(mix_R, reverb_amount)

# -------------------------------
# NORMALIZACIÓN Y EXPORTACIÓN
# -------------------------------
mix_stereo = np.vstack((mix_L, mix_R)).T
max_val = np.max(np.abs(mix_stereo))
if max_val > 0:
    mix_stereo /= max_val

sf.write(FINAL_MIX_PATH, mix_stereo, sr_ref)
st.success(f"🎶 Mezcla final exportada: {FINAL_MIX_PATH}")

# ---------------------------------------------------------
# Bloque de Remasterización
# ---------------------------------------------------------
st.header(" Remasterización automática de la mezcla final")

INPUT_MIX = FINAL_MIX_PATH
OUTPUT_MASTER = os.path.join(OUTPUT_DIR, "mix_master.wav")

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a

def apply_eq(y, sr):
    b, a = butter_bandpass(100, 16000, sr, order=3)
    y_eq = lfilter(b, a, y)
    y_eq += 0.02 * np.random.randn(len(y_eq))
    return y_eq

def compressor(y, threshold=-15.0, ratio=4.0, makeup_gain=5.0):
    rms = np.sqrt(np.mean(y**2))
    y_db = 20 * np.log10(rms + 1e-6)
    gain_reduction = np.clip((threshold - y_db) / ratio, 0, None)
    gain = 10 ** ((makeup_gain - gain_reduction) / 20)
    return y * gain

def limiter(y, ceiling=0.98):
    y = np.clip(y, -ceiling, ceiling)
    return y / np.max(np.abs(y)) * ceiling

y, sr = librosa.load(INPUT_MIX, sr=None, mono=False)
if y.ndim == 1:
    y = np.vstack((y, y))

processed = []
for ch in range(y.shape[0]):
    st.write(f"Procesando canal {ch+1}...")
    track = y[ch]
    eq = apply_eq(track, sr)
    comp = compressor(eq)
    lim = limiter(comp)
    processed.append(lim)

master = np.vstack(processed)
master /= np.max(np.abs(master)) if np.max(np.abs(master)) > 0 else 1.0
sf.write(OUTPUT_MASTER, master.T, sr)
st.success(f"Master final exportado: {OUTPUT_MASTER}")

# ---------------------------------------------------------
# Bloque final de la notebook, Mezcla con canción de prueba
# ---------------------------------------------------------
st.header(" Mezcla con canción de prueba")

SF2_PATH2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
midi_path = os.path.join(OUTPUT_DIR, "maqueta_final.mid")
wav_maqueta_path = os.path.join(OUTPUT_DIR, "maqueta_final.wav")
mix_output_path = os.path.join(OUTPUT_DIR, "mezcla_final.wav")

try:
    midi_io.note_sequence_to_midi_file(maqueta_final, midi_path)
    subprocess.run(
        ["fluidsynth", "-ni", SF2_PATH2, midi_path, "-F", wav_maqueta_path, "-r", "44100", "-g", "1.0"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    st.success("Maqueta convertida a WAV correctamente.")
except Exception as e:
    st.error(f"Error MIDI→WAV: {e}")
    st.stop()

st.subheader("Vuelve a Subir tu canción de prueba (.mp3) para poder mostrarte el como sonara ")
uploaded = st.file_uploader("Archivo MP3", type=["mp3"], key="mix_mp3")
if not uploaded:
    st.info("Sube una canción para continuar.")
    st.stop()

song_path = os.path.join(OUTPUT_DIR, "song_user.mp3")
with open(song_path, "wb") as f:
    f.write(uploaded.read())

maqueta_audio, sr = librosa.load(wav_maqueta_path, sr=44100, mono=True)
song_audio, sr2 = librosa.load(song_path, sr=44100, mono=True)
min_len = min(len(maqueta_audio), len(song_audio))
maqueta_audio = maqueta_audio[:min_len]
song_audio = song_audio[:min_len]

ACOMP_DB = -18
maqueta_audio *= 10 ** (ACOMP_DB / 20)

mix = song_audio + maqueta_audio
mix /= np.max(np.abs(mix)) + 1e-9
sf.write(mix_output_path, mix, 44100)
st.success("🎧 Mezcla final generada correctamente.")
st.audio(mix_output_path)


# ==========================================================
# GUARDAR RESULTADOS EN EL PROYECTO SELECCIONADO, ESTOS ARCHIVOS SON LOS MAS IMPORTANTES QUE GENERA EL PROYECTO
# ==========================================================

# Verificamos que se haya generado la mezcla y que haya un proyecto activo
if st.session_state.get("activar_mezcla", False) and current_project:
    try:
        # Solo intentamos guardar si los archivos físicos existen en el disco temporal
        if os.path.exists(mix_output_path):
            with open(mix_output_path, "rb") as f:
                save_file_for_project(username, current_project, "mezcla_final.wav", f.read())

        if os.path.exists(wav_maqueta_path):
            with open(wav_maqueta_path, "rb") as f:
                save_file_for_project(username, current_project, "maqueta_final.wav", f.read())

        if os.path.exists(midi_path):
            with open(midi_path, "rb") as f:
                save_file_for_project(username, current_project, "maqueta_final.mid", f.read())

        st.success(f"¡Archivos guardados exitosamente en el proyecto: **{current_project}**!")

    except Exception as e:
        st.error(f"Error al persistir archivos en Drive: {e}")

# ===============================
#  Función: Crear carpeta en Drive para usuarios nuevos
# ===============================
def ensure_folder(path):
    """Crea la carpeta en Google Drive si no existe."""
    os.makedirs(path, exist_ok=True)

# ===========================================
#  Función: Guardar feedback de la encuesta que aparece al final, dentro de Google Drive
# ===========================================
def save_feedback_to_drive(
    data_dict,
    folder_path="/content/drive/MyDrive/ProyectoPI/Archivos/Encuesta"
):
    """
    Guarda el feedback como archivo JSON en una carpeta privada del usuario.
    Retorna la ruta completa donde fue guardado.
    """

    ensure_folder(folder_path)

    filename = f"feedback_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    full_path = os.path.join(folder_path, filename)

    with open(full_path, "w") as f:
        json.dump(data_dict, f, indent=4)

    return full_path


# ======================================================
#  Función para probar: Guardar nueva config de entrenamiento
# ======================================================
def update_training_config(
    learning_rate_value,
    config_path="/content/drive/MyDrive/Encuesta/config_entrenamiento.json"
):

    try:
        lr = float(learning_rate_value)
    except:
        return False, "Valor no válido para learning rate"

    config = {"learning_rate": lr}

    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

    return True, config_path
st.header("Encuesta de Retroalimentación por favor ayudame a mejorar este proyecto")

with st.form("encuesta_modelo"):
    calidad = st.slider("Calidad del audio generado (1-10)", 1, 10, 8)
    velocidad = st.slider("Velocidad del proceso (1-10)", 1, 10, 7)

    facilidad = st.slider("¿Qué tan fácil fue usar la aplicación? (1-10)", 1, 10, 9)

    mejora = st.text_area("¿Qué te gustaría mejorar o agregar?")

    enviado = st.form_submit_button("Enviar")

if enviado:

    feedback = {
        "calidad": calidad,
        "velocidad": velocidad,
        "facilidad": facilidad,
        "mejora": mejora
    }

    path = save_feedback_to_drive(feedback)
    st.success(f"Encusesta enviada con exito")



# Mostrar historial de archivos
hist = get_user_history(username)

if not hist:
    st.info("Aún no tienes archivos guardados.")
else:
    for filename in hist:
        filepath = f"{BASE_USER_FOLDER}/{username}/{filename}"
        st.write(f"Archivo: {filename}")

        with open(filepath, "rb") as f:
            st.download_button(
                label="Descargar",
                data=f.read(),
                file_name=filename
            )

        st.markdown("---")
