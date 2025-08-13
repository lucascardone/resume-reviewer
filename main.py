import os
import re
import csv
import yaml
from constantes import ETIQUETAS, FRONTEND, BACKEND, DEVOPS
from pdfminer.high_level import extract_text
import fitz  
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch
from github import Github

# Cargar config y GitHub API
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

MODO = config.get("modo", "completo").lower()

GITHUB_TOKEN = config.get("github", {}).get("token", None)
gh = Github(GITHUB_TOKEN) if (MODO == "completo" and GITHUB_TOKEN) else None

output_dir = "imagenes_extraidas"
os.makedirs(output_dir, exist_ok=True)

def analizar_cv_texto(texto):
    frontend_count = backend_count = devops_count = 0
    tecnologias_encontradas = set()

    palabras = re.findall(r"\b\w[\w\.\+#-]*\b", texto.upper())

    for palabra in palabras:
        if palabra in FRONTEND:
            frontend_count += 1
            tecnologias_encontradas.add(palabra)
        elif palabra in BACKEND:
            backend_count += 1
            tecnologias_encontradas.add(palabra)
        elif palabra in DEVOPS:
            devops_count += 1
            tecnologias_encontradas.add(palabra)

    total = frontend_count + backend_count + devops_count
    if total == 0:
        return 0, 0, 0, []

    return (
        (frontend_count / total) * 100,
        (backend_count / total) * 100,
        (devops_count / total) * 100,
        sorted(tecnologias_encontradas)
    )

def procesar_cv(pdf_path):
    nombre_archivo = os.path.splitext(os.path.basename(pdf_path))[0]
    print(f"\n📄 Procesando: {nombre_archivo}")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    texto = extract_text(pdf_path)

    doc = fitz.open(pdf_path)
    etiquetas_encontradas = set()
    for page_index in range(len(doc)):
        page = doc[page_index]
        for img_index, img in enumerate(page.get_images(full=True), start=1):
            xref = img[0]
            base_image = doc.extract_image(xref)
            img_path = os.path.join(output_dir, f"{nombre_archivo}_p{page_index+1}_i{img_index}.{base_image['ext']}")
            with open(img_path, "wb") as f:
                f.write(base_image["image"])

            img_pil = Image.open(img_path).convert("RGB")
            with torch.no_grad():
                inputs = processor(text=ETIQUETAS, images=img_pil, return_tensors="pt", padding=True)
                outputs = model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=1)
            idx = probs.argmax().item()
            if probs[0][idx].item() >= 0.5:
                etiquetas_encontradas.add(ETIQUETAS[idx].replace(" logo", "").upper())

    if etiquetas_encontradas:
        texto += "\n" + " ".join(etiquetas_encontradas)

    github_repo_urls = re.findall(r"https?://github\.com/[\w\-\._]+/[\w\-\._]+", texto)
    github_user_urls = re.findall(r"https?://github\.com/[\w\-\._]+", texto)
    github_user_urls = [u for u in github_user_urls if u not in github_repo_urls]

    links_de_interes = set(github_user_urls + github_repo_urls)


    frontend_pct, backend_pct, devops_pct, tecnologias = analizar_cv_texto(texto)


    gh_perfil = "No buscado" if MODO == "incompleto" else "No encontrado"
    total_repos = total_stars = total_forks = total_commits = 0
    repo_stats = []

    if MODO == "completo" and gh:
        for user_url in set(github_user_urls):
            username = user_url.rstrip("/").split("/")[-1]
            try:
                user = gh.get_user(username)
                repos = list(user.get_repos())
                gh_perfil = username
                total_repos = len(repos)
                total_stars = sum(r.stargazers_count for r in repos)
                total_forks = sum(r.forks_count for r in repos)
                for r in repos:
                    try:
                        total_commits += r.get_commits().totalCount
                    except:
                        pass
            except Exception as e:
                print(f"⚠ No se pudo obtener datos del perfil {username}: {e}")

        # Repos sueltos
        for url in set(github_repo_urls):
            owner_repo = "/".join(url.split("/")[-2:])
            try:
                repo = gh.get_repo(owner_repo)
                commits = repo.get_commits().totalCount
                repo_stats.append(f"{owner_repo} (commits={commits}, stars={repo.stargazers_count}, forks={repo.forks_count})")
            except Exception as e:
                repo_stats.append(f"{owner_repo} (error: {e})")

    return {
        "Nombre": nombre_archivo,
        "Frontend %": f"{frontend_pct:.1f}",
        "Backend %": f"{backend_pct:.1f}",
        "DevOps %": f"{devops_pct:.1f}",
        "Tecnologías": ", ".join(tecnologias),
        "Links": ", ".join(sorted(links_de_interes)),
        "GitHub Usuario": gh_perfil,
        "Repositorios": total_repos,
        "Estrellas": total_stars,
        "Forks": total_forks,
        "Commits totales": total_commits,
        "Repos detectados": "; ".join(repo_stats)
    }

def main():
    curriculums_folder = "curriculums"
    csv_path = "resultados_candidatos.csv"
    resultados = []

    nombres_procesados = set()
    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                nombres_procesados.add(row["Nombre"])

    for archivo in os.listdir(curriculums_folder):
        if archivo.lower().endswith(".pdf"):
            ruta_pdf = os.path.join(curriculums_folder, archivo)
            nombre_archivo = os.path.splitext(archivo)[0]

            if nombre_archivo in nombres_procesados:
                continue

            resultados.append(procesar_cv(ruta_pdf))

    if resultados:
        file_exists = os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as csvfile:
            fieldnames = [
                "Nombre", "Frontend %", "Backend %", "DevOps %",
                "Tecnologías", "Links", "GitHub Usuario", "Repositorios",
                "Estrellas", "Forks", "Commits totales", "Repos detectados"
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            # Si el archivo no existía, escribimos encabezado
            if not file_exists:
                writer.writeheader()

            for r in resultados:
                writer.writerow(r)

    print(f"\n✅ CSV actualizado: {csv_path}")

if __name__ == "__main__":
    main()