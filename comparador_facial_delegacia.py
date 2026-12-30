#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comparador Facial Biométrico Local (YuNet + SFace) - Polícia Civil RS
---------------------------------------------------------------------
Utiliza detecção/alinhamento facial YuNet e extração de embeddings biométricos
SFace (128 dimensões, OpenCV ONNX) para comparar rostos em um banco de imagens
local ou na rede e gerar ranking_facial.json com as 5 fotos mais semelhantes
para importação automática no Reconhecimento Fotográfico.

Uso:
  - Interface gráfica (padrão):
      python comparador_facial_delegacia.py
  - Baixar modelos ONNX oficiais:
      python comparador_facial_delegacia.py --baixar-modelos
  - Linha de comando (sem janela):
      python comparador_facial_delegacia.py --alvo "suspeito.jpg" --pasta "C:\\Banco" --saida "ranking_facial.json"
"""

import argparse
import base64
import hashlib
import json
import math
import os
import sys
import urllib.request
import webbrowser
from pathlib import Path

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

try:
    from PIL import Image, ImageOps
    HAS_PIL = True
except Exception:
    HAS_PIL = False

EXTENSOES_IMG = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LIMIAR_CONFIANCA_PCT = 65.0

MODELOS_DIR = Path(__file__).resolve().parent / "modelos"
YUNET_NOME = "face_detection_yunet_2023mar.onnx"
SFACE_NOME = "face_recognition_sface_2021dec.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"


def _caminho_config_local() -> Path:
    appdata = os.environ.get("APPDATA") or os.environ.get("LOCALAPPDATA")
    if appdata:
        base = Path(appdata) / "ESCRIBA_Comparador_Facial"
    else:
        base = Path.home() / ".escriba_comparador_facial"
    try:
        base.mkdir(parents=True, exist_ok=True)
        return base / "config_comparador.json"
    except Exception:
        return Path(__file__).resolve().parent / "config_comparador.json"


def carregar_config_comparador() -> dict:
    cfg_path = _caminho_config_local()
    try:
        if cfg_path.exists():
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def salvar_config_comparador(dados: dict):
    cfg_path = _caminho_config_local()
    try:
        atual = carregar_config_comparador()
        atual.update(dados or {})
        cfg_path.write_text(json.dumps(atual, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def obter_url_reconhecimento() -> str:
    porta = 8088
    candidatos = [
        Path(__file__).resolve().parent.parent.parent / "apps.json",
        Path(__file__).resolve().parent.parent / "apps.json",
    ]
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidatos.append(Path(appdata) / "escriba-hub-pcrs" / "apps.json")
        candidatos.append(Path(appdata) / "ESCRIBA HUB - Policia Civil RS" / "apps.json")
    for p_cfg in candidatos:
        try:
            if p_cfg.exists():
                obj = json.loads(p_cfg.read_text(encoding="utf-8"))
                for a in obj.get("apps", []):
                    if isinstance(a, dict) and a.get("id") == "reconhecimento_foto" and a.get("porta"):
                        porta = int(a["porta"])
                        break
                break
        except Exception:
            continue
    return f"http://localhost:{porta}/?etapa=3"


def _hash_arquivo_sha256(caminho: Path) -> str:
    try:
        h = hashlib.sha256()
        with open(caminho, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


def modelos_disponiveis() -> tuple[bool, Path, Path]:
    p_yunet = MODELOS_DIR / YUNET_NOME
    p_sface = MODELOS_DIR / SFACE_NOME
    ok = (
        p_yunet.exists() and p_yunet.stat().st_size > 100_000
        and p_sface.exists() and p_sface.stat().st_size > 1_000_000
    )
    return ok, p_yunet, p_sface


def baixar_modelos_onnx(callback_log=None) -> tuple[bool, str]:
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    itens = [
        (YUNET_NOME, YUNET_URL, 100_000),
        (SFACE_NOME, SFACE_URL, 1_000_000),
    ]
    for nome, url, min_bytes in itens:
        destino = MODELOS_DIR / nome
        if destino.exists() and destino.stat().st_size >= min_bytes:
            if callback_log:
                callback_log(f"Modelo já presente: {nome}")
            continue
        if callback_log:
            callback_log(f"Baixando {nome}...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ESCRIBA-Comparador-PCRS/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                dados = resp.read()
            if len(dados) < min_bytes:
                return False, f"Download incompleto para {nome} ({len(dados)} bytes)."
            destino.write_bytes(dados)
            if callback_log:
                callback_log(f"Modelo salvo: {destino}")
        except Exception as err:
            return False, f"Falha ao baixar {nome}: {err}"
    return True, "Modelos YuNet e SFace prontos."


def _carregar_imagem_arquivo(caminho: Path):
    if not HAS_CV2:
        raise RuntimeError("Biblioteca opencv-python não instalada.")
    if HAS_PIL:
        try:
            with Image.open(str(caminho)) as pil_raw:
                pil_img = ImageOps.exif_transpose(pil_raw).convert("RGB")
                return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            pass
    try:
        data = np.fromfile(str(caminho), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    except Exception:
        pass
    return None


def _imagem_para_data_url(img_bgr, max_dim: int = 420) -> str:
    h, w = img_bgr.shape[:2]
    esc = min(1.0, max_dim / float(max(h, w, 1)))
    if esc < 1.0:
        img_bgr = cv2.resize(img_bgr, (max(1, int(w * esc)), max(1, int(h * esc))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def calibrar_similaridade_cosseno(cos_sim: float) -> float:
    """
    Calibra a similaridade por cosseno do SFace (limiar oficial ~0.363):
      - cos <= 0.00 -> 0.0%
      - cos = 0.25  -> 35.0% (pessoas diferentes)
      - cos = 0.363 -> 65.0% (limiar mínimo de correspondência biométrica)
      - cos = 0.60  -> 87.4% (mesma pessoa com variação de luz/ângulo)
      - cos >= 0.85 -> 97.7% - 99.8% (correspondência muito forte)
    """
    c = float(cos_sim)
    if c <= 0.0:
        return 0.0
    if c < 0.25:
        return round((c / 0.25) * 35.0, 1)
    if c < 0.363:
        pct = 35.0 + ((c - 0.25) / (0.363 - 0.25)) * (65.0 - 35.0)
        return round(pct, 1)
    # Acima do limiar 0.363: escala suave até 99.8%
    t = min(1.0, (c - 0.363) / (0.98 - 0.363))
    pct = 65.0 + (1.0 - math.pow(1.0 - t, 1.85)) * (99.8 - 65.0)
    return round(min(99.8, max(65.0, pct)), 1)


class AnalisadorFacialBiometrico:
    def __init__(self):
        self.cache_arquivos = {}
        self.detector = None
        self.recognizer = None
        self._carregar_modelos()

    def _carregar_modelos(self) -> bool:
        ok, p_yunet, p_sface = modelos_disponiveis()
        if not ok or not HAS_CV2:
            self.detector = None
            self.recognizer = None
            return False
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError("Sua versão do opencv-python é muito antiga. Execute o .bat para atualizar.")
        self.detector = cv2.FaceDetectorYN.create(
            str(p_yunet),
            "",
            (320, 320),
            score_threshold=0.55,
            nms_threshold=0.3,
            top_k=5000,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(p_sface), "")
        return True

    def modelos_prontos(self) -> bool:
        if self.detector is not None and self.recognizer is not None:
            return True
        return self._carregar_modelos()

    @staticmethod
    def _redimensionar_para_deteccao(img_bgr, max_lado: int = 1280):
        h, w = img_bgr.shape[:2]
        maior = max(h, w)
        if maior <= max_lado:
            return img_bgr, 1.0
        esc = max_lado / float(maior)
        nova = cv2.resize(img_bgr, (max(1, int(w * esc)), max(1, int(h * esc))), interpolation=cv2.INTER_AREA)
        return nova, esc

    @staticmethod
    def _descritor_visual_direto(img_bgr):
        thumb_rgb = cv2.resize(img_bgr, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        v = thumb_rgb.flatten()
        v_norm = v - np.mean(v)
        n = np.linalg.norm(v_norm)
        return (v_norm / n) if n > 1e-8 else v_norm, thumb_rgb

    def _detectar_maior_rosto(self, img_bgr):
        img_det, _ = self._redimensionar_para_deteccao(img_bgr, 1280)
        h, w = img_det.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img_det)
        if faces is None or len(faces) == 0:
            # Tenta com imagem com leve padding caso o rosto esteja muito próximo da borda
            pad_y, pad_x = max(20, int(h * 0.15)), max(20, int(w * 0.15))
            img_pad = cv2.copyMakeBorder(img_det, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
            hp, wp = img_pad.shape[:2]
            self.detector.setInputSize((wp, hp))
            _, faces_pad = self.detector.detect(img_pad)
            if faces_pad is None or len(faces_pad) == 0:
                return None, None
            melhor = max(faces_pad, key=lambda f: float(f[2] * f[3]))
            return img_pad, melhor
        melhor = max(faces, key=lambda f: float(f[2] * f[3]))
        return img_det, melhor

    def extrair_descritor(self, img_bgr, sha256: str = ""):
        if img_bgr is None:
            return None
        if not self.modelos_prontos():
            raise RuntimeError(
                "Modelos biométricos (YuNet + SFace) não encontrados na pasta 'modelos\\'. "
                "Execute '1_instalar_comparador_facial.bat' ou clique em baixar modelos."
            )

        vis_vec, vis_thumb = self._descritor_visual_direto(img_bgr)
        img_det, face = self._detectar_maior_rosto(img_bgr)
        if face is None:
            return {
                "sha256": sha256,
                "feat": None,
                "vis_vec": vis_vec,
                "vis_thumb": vis_thumb,
                "rosto_detectado": False,
                "conf_det": 0.0,
            }

        alinhado = self.recognizer.alignCrop(img_det, face)
        feat = self.recognizer.feature(alinhado)
        return {
            "sha256": sha256,
            "feat": feat,
            "vis_vec": vis_vec,
            "vis_thumb": vis_thumb,
            "rosto_detectado": True,
            "conf_det": float(face[-1]),
        }

    def comparar(self, desc_alvo, desc_cand):
        if desc_alvo is None or desc_cand is None:
            return 0.0, "Imagem ilegível", False

        if desc_alvo.get("sha256") and desc_alvo["sha256"] == desc_cand.get("sha256"):
            return 100.0, "Correspondência exata (mesmo arquivo do banco)", True

        mae_vis = float(np.mean(np.abs(desc_alvo["vis_thumb"] - desc_cand["vis_thumb"])))
        cos_vis = float(np.clip(np.dot(desc_alvo["vis_vec"], desc_cand["vis_vec"]), -1.0, 1.0))
        if mae_vis < 0.032 and cos_vis > 0.965:
            pct_exato = round(min(99.9, max(98.5, cos_vis * 100.0)), 1)
            return pct_exato, f"Correspondência visual direta ({pct_exato:.1f}%)", True

        if desc_alvo.get("feat") is None:
            return 0.0, "Rosto não detectado na foto alvo", False
        if desc_cand.get("feat") is None:
            return 0.0, "Rosto não detectado nesta foto do banco", False

        cos_sf = float(self.recognizer.match(desc_alvo["feat"], desc_cand["feat"], cv2.FaceRecognizerSF_FR_COSINE))
        pct = calibrar_similaridade_cosseno(cos_sf)
        return pct, f"Biometria SFace (cos={cos_sf:.3f})", False

    def analisar_pasta(self, pasta_str: str, img_alvo_bgr, top_n: int = 5, alvo_sha256: str = ""):
        pasta = Path(pasta_str)
        if not pasta.exists() or not pasta.is_dir():
            raise FileNotFoundError(f"Pasta não encontrada: {pasta_str}")

        desc_alvo = self.extrair_descritor(img_alvo_bgr, sha256=alvo_sha256)
        if desc_alvo is None:
            raise ValueError("Não foi possível ler a imagem de comparação.")
        if not desc_alvo["rosto_detectado"]:
            raise ValueError(
                "Nenhum rosto nítido foi detectado na foto de comparação (alvo). "
                "Use uma foto com rosto visível e tente novamente."
            )

        resultados = []
        for arq in pasta.rglob("*"):
            if not arq.is_file() or arq.suffix.lower() not in EXTENSOES_IMG:
                continue
            try:
                stat = arq.stat()
                chave = f"{arq}|{stat.st_mtime_ns}|{stat.st_size}"
                if chave not in self.cache_arquivos:
                    img = _carregar_imagem_arquivo(arq)
                    if img is None:
                        continue
                    sha_cand = _hash_arquivo_sha256(arq)
                    desc = self.extrair_descritor(img, sha256=sha_cand)
                    thumb = _imagem_para_data_url(img, 420)
                    self.cache_arquivos[chave] = {
                        "desc": desc,
                        "dataUrl": thumb,
                    }
                cached = self.cache_arquivos[chave]
                pct, det, exata = self.comparar(desc_alvo, cached["desc"])
                rel = str(arq.relative_to(pasta))
                resultados.append({
                    "fileName": arq.name,
                    "relativePath": rel,
                    "percentual": pct,
                    "correspondencia_exata": exata,
                    "rosto_detectado": bool(cached["desc"]["rosto_detectado"]),
                    "detalhes": det,
                    "dataUrl": cached["dataUrl"],
                })
            except Exception:
                continue

        resultados.sort(key=lambda x: (1 if x.get("correspondencia_exata") else 0, x["percentual"]), reverse=True)
        return resultados[:max(1, int(top_n))], len(resultados), bool(desc_alvo["rosto_detectado"])


def executar_analise_e_salvar(analisador, alvo_path: str, pasta_path: str, saida_path: str, top_n: int = 5):
    alvo_p = Path(alvo_path)
    img_alvo = _carregar_imagem_arquivo(alvo_p)
    if img_alvo is None:
        raise ValueError(f"Não foi possível abrir a foto alvo: {alvo_path}")
    alvo_sha = _hash_arquivo_sha256(alvo_p)
    ranking, total, alvo_ok = analisador.analisar_pasta(pasta_path, img_alvo, top_n=top_n, alvo_sha256=alvo_sha)
    alvo_thumb = _imagem_para_data_url(img_alvo, 360)
    suspeito_top = ranking[0] if ranking else None
    suspeito_identificado = bool(
        suspeito_top and (suspeito_top.get("correspondencia_exata") or suspeito_top.get("percentual", 0) >= LIMIAR_CONFIANCA_PCT)
    )
    payload = {
        "ok": True,
        "engine": "OpenCV YuNet + SFace (Biometria Facial Neural 128D)",
        "limiar_confianca": LIMIAR_CONFIANCA_PCT,
        "alvo_nome": alvo_p.name,
        "alvo_data_url": alvo_thumb,
        "alvo_rosto_detectado": alvo_ok,
        "total_analisadas": total,
        "suspeito_identificado": suspeito_identificado,
        "suspeito_principal": suspeito_top.get("fileName") if suspeito_identificado and suspeito_top else "",
        "ranking": ranking,
    }
    Path(saida_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def abrir_interface_grafica(analisador, pasta_inicial: str):
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.title("Comparador Facial Biométrico (YuNet + SFace) - Polícia Civil RS")
    root.geometry("710x540")
    root.resizable(False, False)

    var_pasta = tk.StringVar(value=pasta_inicial)
    var_alvo = tk.StringVar(value="")
    var_top = tk.IntVar(value=5)
    var_abrir_rec = tk.BooleanVar(value=True)

    tk.Label(
        root,
        text="COMPARADOR FACIAL BIOMÉTRICO LOCAL — YuNet + SFace (USO INVESTIGATIVO)",
        font=("Segoe UI", 10, "bold"),
        pady=10,
    ).pack()

    frm = tk.Frame(root, padx=16, pady=6)
    frm.pack(fill="both", expand=True)

    def escolher_pasta():
        atual = var_pasta.get().strip()
        ini = atual if atual and os.path.isdir(atual) else None
        sel = filedialog.askdirectory(title="Selecione a pasta do Banco de Imagens", initialdir=ini)
        if sel:
            var_pasta.set(sel)
            salvar_config_comparador({"ultima_pasta": sel})

    tk.Label(frm, text="1. Pasta do Banco de Imagens (salva automaticamente ao escolher):", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky="w")
    tk.Entry(frm, textvariable=var_pasta, width=66).grid(row=1, column=0, padx=(0, 6), pady=(2, 10))
    tk.Button(frm, text="Procurar Pasta...", command=escolher_pasta).grid(row=1, column=1, pady=(2, 10))

    tk.Label(frm, text="2. Foto de Comparação (Alvo / Suspeito):", font=("Segoe UI", 9, "bold")).grid(row=2, column=0, sticky="w")
    tk.Entry(frm, textvariable=var_alvo, width=66).grid(row=3, column=0, padx=(0, 6), pady=(2, 8))
    tk.Button(
        frm,
        text="Escolher Foto...",
        command=lambda: var_alvo.set(
            filedialog.askopenfilename(
                title="Selecione a foto de comparação",
                filetypes=[("Imagens", "*.jpg *.jpeg *.png *.webp *.bmp")],
            ) or var_alvo.get()
        ),
    ).grid(row=3, column=1, pady=(2, 8))

    tk.Checkbutton(
        frm,
        text="Abrir Reconhecimento Fotográfico automaticamente ao terminar a pesquisa",
        variable=var_abrir_rec,
        font=("Segoe UI", 9),
    ).grid(row=4, column=0, columnspan=2, sticky="w", pady=(0, 8))

    txt_log = tk.Text(frm, height=12, width=82, font=("Consolas", 9))
    txt_log.grid(row=6, column=0, columnspan=2, pady=(10, 6))

    ok_mod, _, _ = modelos_disponiveis()
    if not ok_mod:
        txt_log.insert(
            tk.END,
            "ATENÇÃO: Os modelos YuNet/SFace ainda não estão na pasta 'modelos\\'.\n"
            "Ao clicar em 'Analisar Rostos', o sistema tentará baixar (~38 MB) ou execute '1_instalar_comparador_facial.bat'.\n",
        )

    def abrir_reconhecimento_navegador():
        url_rec = obter_url_reconhecimento()
        webbrowser.open(url_rec)
        txt_log.insert(tk.END, f"\nReconhecimento Fotográfico aberto no navegador: {url_rec}\n")

    def rodar():
        pasta = var_pasta.get().strip()
        alvo = var_alvo.get().strip()
        if not pasta or not os.path.isdir(pasta):
            messagebox.showwarning("Atenção", "Escolha uma pasta válida para o Banco de Imagens.")
            return
        if not alvo or not os.path.isfile(alvo):
            messagebox.showwarning("Atenção", "Selecione uma foto válida para comparação.")
            return

        if not analisador.modelos_prontos():
            resp = messagebox.askyesno(
                "Baixar Modelos Biométricos",
                "Os modelos YuNet + SFace (~38 MB) ainda não foram baixados para a pasta 'modelos\\'.\n\nDeseja baixar agora?",
            )
            if not resp:
                return
            txt_log.delete("1.0", tk.END)
            txt_log.insert(tk.END, "Baixando modelos oficiais OpenCV (YuNet + SFace)...\n")
            root.update()
            ok_dl, msg_dl = baixar_modelos_onnx(lambda m: (txt_log.insert(tk.END, m + "\n"), root.update()))
            if not ok_dl:
                messagebox.showerror("Erro no Download", msg_dl)
                return

        salvar_config_comparador({"ultima_pasta": pasta})
        saida = str(Path(pasta) / "ranking_facial.json")
        txt_log.delete("1.0", tk.END)
        txt_log.insert(tk.END, "Analisando biometria facial do banco de imagens (YuNet + SFace)...\n")
        root.update()
        try:
            res = executar_analise_e_salvar(analisador, alvo, pasta, saida, top_n=var_top.get())
            txt_log.insert(tk.END, f"Motor: {res['engine']}\n")
            txt_log.insert(tk.END, f"Fotos analisadas: {res['total_analisadas']}\n")
            txt_log.insert(tk.END, f"Arquivo gerado na pasta: {saida}\n\n")
            if res.get("suspeito_identificado") and res["ranking"]:
                top1 = res["ranking"][0]
                txt_log.insert(tk.END, f"SUSPEITO IDENTIFICADO: {top1['fileName']} ({top1['percentual']}%)\n\n")
            else:
                txt_log.insert(
                    tk.END,
                    f"AVISO: Nenhuma foto atingiu o limiar biométrico mínimo ({LIMIAR_CONFIANCA_PCT:.0f}%).\n"
                    "Nenhuma correspondência forte encontrada no banco para este rosto.\n\n",
                )
            txt_log.insert(tk.END, "TOP 5 MAIS SEMELHANTES:\n")
            for idx, item in enumerate(res["ranking"], 1):
                marc = " [EXATA]" if item.get("correspondencia_exata") else ""
                txt_log.insert(tk.END, f"  {idx}. {item['fileName']} -> {item['percentual']}%{marc} ({item['detalhes']})\n")
            txt_log.insert(tk.END, "\nPronto! Na Etapa 3 do Reconhecimento Fotográfico, conecte a mesma pasta para ver o resultado.\n")
            if var_abrir_rec.get():
                abrir_reconhecimento_navegador()
        except Exception as err:
            messagebox.showerror("Erro", str(err))

    btns_row = tk.Frame(frm)
    btns_row.grid(row=5, column=0, columnspan=2, sticky="ew")
    btns_row.columnconfigure(0, weight=3)
    btns_row.columnconfigure(1, weight=1)

    tk.Button(
        btns_row,
        text="Analisar Rostos e Gerar Ranking (YuNet + SFace)",
        command=rodar,
        bg="#111827",
        fg="#ffffff",
        font=("Segoe UI", 10, "bold"),
        pady=6,
    ).grid(row=0, column=0, sticky="ew", padx=(0, 6))

    tk.Button(
        btns_row,
        text="Abrir Reconhecimento",
        command=abrir_reconhecimento_navegador,
        bg="#7e22ce",
        fg="#ffffff",
        font=("Segoe UI", 9, "bold"),
        pady=6,
    ).grid(row=0, column=1, sticky="ew")

    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Comparador Facial Biométrico Local (YuNet + SFace) - Polícia Civil RS")
    parser.add_argument("--pasta", default="", help="Pasta do banco de imagens")
    parser.add_argument("--alvo", default="", help="Caminho da foto alvo (opcional para modo linha de comando)")
    parser.add_argument("--saida", default="", help="Arquivo JSON de saída (padrão: ranking_facial.json na pasta)")
    parser.add_argument("--top", type=int, default=5, help="Quantidade de fotos mais semelhantes")
    parser.add_argument("--baixar-modelos", action="store_true", help="Baixa os modelos ONNX oficiais YuNet + SFace")
    args = parser.parse_args()

    if args.baixar_modelos:
        ok, msg = baixar_modelos_onnx(print)
        print(msg)
        sys.exit(0 if ok else 1)

    if not HAS_CV2:
        print("ERRO: opencv-python não encontrado. Execute primeiro '1_instalar_comparador_facial.bat'.")
        sys.exit(1)

    cfg = carregar_config_comparador()
    pasta_arg = (args.pasta or "").strip()
    if pasta_arg and os.path.isdir(pasta_arg):
        pasta_inicial = pasta_arg
    else:
        salva = (cfg.get("ultima_pasta") or "").strip()
        pasta_inicial = salva if salva and os.path.isdir(salva) else ""

    analisador = AnalisadorFacialBiometrico()

    if args.alvo:
        if not pasta_inicial:
            print("ERRO: Informe --pasta com um diretório válido.")
            sys.exit(1)
        salvar_config_comparador({"ultima_pasta": pasta_inicial})
        saida = args.saida or str(Path(pasta_inicial) / "ranking_facial.json")
        res = executar_analise_e_salvar(analisador, args.alvo, pasta_inicial, saida, top_n=args.top)
        print(f"Ranking salvo em {saida} ({len(res['ranking'])} selecionadas de {res['total_analisadas']} analisadas).")
    else:
        abrir_interface_grafica(analisador, pasta_inicial)


if __name__ == "__main__":
    main()
