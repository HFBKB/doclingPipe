#!/usr/bin/env python3
"""
Script d'extraction haute fidélité de PDF vers Markdown avec IBM Docling.
Initialisé par fichier de configuration externe YAML.
Compatible Python 3.14.5, Docling v2.100.0, pypdf 6.13.1 et PyYAML.
"""

import argparse
import gc
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("DoclingConverter")

try:
    import yaml
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from pypdf import PdfReader, PdfWriter
except ImportError as e:
    logger.critical(
        "Une dépendance essentielle est manquante (docling, pypdf, pyyaml)."
    )
    raise e


class TechnicalDocConverter:
    """Gère la conversion de manuels techniques PDF via configuration YAML."""

    def __init__(self, config_name: str = "convert_docling_conf.yaml"):
        # Détermination du chemin absolu par rapport au script
        script_dir = Path(__file__).parent
        self.config_path = script_dir / config_name

        self.config = self._load_config()
        self.input_dir = Path(self.config.get("paths", {}).get("input_dir", "./input"))
        self.output_dir = Path(
            self.config.get("paths", {}).get("output_dir", "./output")
        )

        # Charger les paramètres de batching
        batch_cfg = self.config.get("batching", {})
        self.batch_enabled = batch_cfg.get("enabled", True)
        self.batch_size = batch_cfg.get("size", 50)
        self.batch_resume = batch_cfg.get("resume", True)

        self._init_directories()

    def _load_config(self) -> Dict[str, Any]:
        """Charge le fichier de configuration YAML de manière sécurisée."""
        if not self.config_path.exists():
            logger.warning(
                f"Fichier de configuration '{self.config_path.name}' introuvable dans {self.config_path.parent}. Profil par défaut appliqué."
            )
            return {}
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                logger.info(
                    f"Fichier de configuration '{self.config_path.name}' chargé avec succès."
                )
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.error(
                f"Erreur lors de la lecture du fichier YAML : {e}. Profil par défaut appliqué."
            )
            return {}

    def _init_directories(self) -> None:
        """Crée les répertoires d'entrée et de sortie s'ils n'existent pas."""
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _build_pipeline_options(self, no_images: bool) -> PdfPipelineOptions:
        """Configure les options du pipeline à partir des variables du fichier YAML."""
        options = PdfPipelineOptions()
        pipe_cfg = self.config.get("pipeline", {})

        # Injection des variables configurées validées par Pydantic
        options.do_ocr = pipe_cfg.get("do_ocr", False)
        options.do_formula_enrichment = pipe_cfg.get("do_formula_enrichment", False)

        # Configuration de la structure des tableaux
        options.do_table_structure = True
        options.table_structure_options.mode = pipe_cfg.get("table_mode", "fast")

        # Gestion de l'extraction des images
        if no_images:
            options.images_scale = 0.0
            options.generate_page_images = False
        else:
            options.generate_page_images = pipe_cfg.get("generate_page_images", True)
            options.images_scale = pipe_cfg.get("images_scale", 1.0)

        return options

    def _extract_page_range(self, pdf_path: Path, page_range: Tuple[int, int]) -> Path:
        """Extrait les pages cibles et génère un fichier PDF temporaire léger via pypdf."""
        start_page, end_page = page_range
        temp_pdf_path = (
            pdf_path.parent / f"~temp_{start_page}_{end_page}_{pdf_path.name}"
        )

        logger.info(
            f"Extraction physique des pages {start_page} à {end_page} via pypdf..."
        )

        reader = PdfReader(pdf_path)
        writer = PdfWriter()
        total_pages = len(reader.pages)

        # Ajustement des index (0-based pour pypdf, 1-based pour l'utilisateur)
        start_idx = max(0, start_page - 1)
        end_idx = min(total_pages, end_page)

        for idx in range(start_idx, end_idx):
            writer.add_page(reader.pages[idx])

        with open(temp_pdf_path, "wb") as f:
            writer.write(f)

        return temp_pdf_path

    def convert_single_pdf(
        self,
        pdf_path: Path,
        no_images: bool,
        page_range: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Convertit un fichier PDF unique en isolant la plage de pages ciblée (gère le batching automatique)."""
        logger.info(f"Début du traitement de : {pdf_path.name}")

        try:
            reader = PdfReader(pdf_path)
            total_pages = len(reader.pages)
        except Exception as e:
            logger.error(f"Impossible de lire le fichier PDF {pdf_path.name} : {e}")
            return

        # Détermination des bornes opérationnelles globales
        start_page, end_page = page_range if page_range else (1, total_pages)
        target_span = end_page - start_page + 1

        # Application adaptative du mode batching
        if self.batch_enabled and target_span > self.batch_size:
            logger.info(
                f"Mode Lot (Batching) activé pour {pdf_path.name}. Segmentations de {self.batch_size} pages."
            )

            if page_range:
                output_filename = f"{pdf_path.stem}_p{page_range[0]}-{page_range[1]}.md"
            else:
                output_filename = f"{pdf_path.stem}.md"
            output_file_path = self.output_dir / output_filename

            # Génération des plages de lots
            batches = []
            for b_start in range(start_page, end_page + 1, self.batch_size):
                b_end = min(b_start + self.batch_size - 1, end_page)
                batches.append((b_start, b_end))

            part_files = []
            all_batches_success = True

            for b_start, b_end in batches:
                part_filename = f"{pdf_path.stem}_part_{b_start}_{b_end}.md"
                part_file_path = self.output_dir / part_filename
                part_files.append(part_file_path)

                # Logique de reprise sur erreur (Checkpoint)
                if self.batch_resume and part_file_path.exists():
                    logger.info(
                        f"Lot [{b_start}-{b_end}] déjà converti. Passage au lot suivant."
                    )
                    continue

                logger.info(f"Traitement exclusif du lot [{b_start}-{b_end}]...")
                target_path = None
                try:
                    target_path = self._extract_page_range(pdf_path, (b_start, b_end))

                    pipeline_options = self._build_pipeline_options(no_images=no_images)
                    pdf_options = PdfFormatOption(pipeline_options=pipeline_options)

                    converter = DocumentConverter(
                        allowed_formats=[InputFormat.PDF],
                        format_options={InputFormat.PDF: pdf_options},
                    )

                    result = converter.convert(target_path)
                    markdown_content = result.document.export_to_markdown()

                    with open(part_file_path, "w", encoding="utf-8") as f:
                        f.write(markdown_content)

                    logger.info(f"Lot [{b_start}-{b_end}] traité avec succès.")

                except Exception as error:
                    logger.error(
                        f"Échec critique sur le lot [{b_start}-{b_end}] : {error}",
                        exc_info=True,
                    )
                    all_batches_success = False
                    break
                finally:
                    if target_path and target_path.exists():
                        try:
                            os.remove(target_path)
                        except OSError:
                            pass
                    # Forcer la libération de la mémoire RAM C++ non collectée automatiquement
                    gc.collect()

            # Fusion finale uniquement si l'intégralité des sous-lots est validée
            if all_batches_success:
                logger.info(
                    f"Tous les segments de {pdf_path.name} sont validés. Assemblage final en cours..."
                )
                try:
                    with open(output_file_path, "w", encoding="utf-8") as outfile:
                        for pf in part_files:
                            if pf.exists():
                                with open(pf, "r", encoding="utf-8") as infile:
                                    outfile.write(infile.read())
                                    # Séparateur structurel neutre pour SharePoint Copilot
                                    outfile.write("\n\n---\n\n")

                    logger.info(
                        f"Fichier unique généré avec succès : {output_file_path}"
                    )

                    # Nettoyage des résidus de parties Markdown
                    for pf in part_files:
                        if pf.exists():
                            os.remove(pf)
                except Exception as e:
                    logger.error(
                        f"Erreur lors de l'assemblage des fichiers Markdown : {e}"
                    )
            else:
                logger.warning(
                    "Processus suspendu suite à une erreur de segment. Corrigez ou relancez le script pour reprendre."
                )

        else:
            # Traitement monolithique standard (pour petits documents ou si batch désactivé)
            target_path = pdf_path
            is_temporary = False

            if page_range:
                try:
                    target_path = self._extract_page_range(pdf_path, page_range)
                    is_temporary = True
                except Exception as e:
                    logger.error(f"Impossible de segmenter le PDF : {e}")
                    return

            pipeline_options = self._build_pipeline_options(no_images=no_images)
            pdf_options = PdfFormatOption(pipeline_options=pipeline_options)

            converter = DocumentConverter(
                allowed_formats=[InputFormat.PDF],
                format_options={InputFormat.PDF: pdf_options},
            )

            try:
                result = converter.convert(target_path)

                if page_range:
                    output_filename = (
                        f"{pdf_path.stem}_p{page_range[0]}-{page_range[1]}.md"
                    )
                else:
                    output_filename = f"{pdf_path.stem}.md"

                output_file_path = self.output_dir / output_filename
                markdown_content = result.document.export_to_markdown()

                with open(output_file_path, "w", encoding="utf-8") as f:
                    f.write(markdown_content)

                logger.info(
                    f"Conversion réussie ! Enregistré sous : {output_file_path}"
                )

            except Exception as error:
                logger.error(
                    f"Erreur lors de la conversion de {pdf_path.name} : {error}",
                    exc_info=True,
                )
            finally:
                if is_temporary and target_path.exists():
                    try:
                        os.remove(target_path)
                    except OSError:
                        pass
                gc.collect()

    def process_all_inputs(
        self, no_images: bool, page_range: Optional[Tuple[int, int]] = None
    ) -> None:
        """Parcourt le dossier d'entrée et traite les PDF de manière séquentielle."""
        pdf_files = [
            f for f in self.input_dir.glob("*.pdf") if not f.name.startswith("~temp_")
        ]

        if not pdf_files:
            logger.warning(
                f"Aucun fichier PDF valide trouvé dans : {self.input_dir.resolve()}"
            )
            return

        logger.info(
            f"{len(pdf_files)} document(s) détecté(s) prêt(s) à être traité(s)."
        )

        for pdf_file in pdf_files:
            self.convert_single_pdf(
                pdf_file, no_images=no_images, page_range=page_range
            )


def parse_page_range(value: str) -> Tuple[int, int]:
    """Parse et valide l'argument de plage de pages du CLI (ex: '1580-1596')."""
    try:
        parts = value.split("-")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                "La plage doit suivre le format 'début-fin' (ex: 1580-1596)"
            )
        start, end = int(parts[0]), int(parts[1])
        if start < 1 or end < start:
            raise argparse.ArgumentTypeError("Plage incohérente.")
        return start, end
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Les numéros de pages doivent être des entiers."
        )


def main() -> None:
    """Point d'entrée du CLI Python."""
    parser = argparse.ArgumentParser(
        description="Convertisseur Docling v2 piloté par fichier de configuration YAML."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="convert_docling_conf.yaml",
        help="Nom du fichier de configuration YAML présent dans le dossier du script (par défaut: convert_docling_conf.yaml)",
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Désactive de force le traitement des images pour économiser un maximum de RAM.",
    )
    parser.add_argument(
        "--pages",
        type=parse_page_range,
        default=None,
        help="Plage de pages à extraire. Exemple: '1580-1596'",
    )

    args = parser.parse_args()

    # Lancement du traitement
    converter = TechnicalDocConverter(config_name=args.config)
    converter.process_all_inputs(no_images=args.no_images, page_range=args.pages)


if __name__ == "__main__":
    main()
