"""CLI entrypoint — soporta URLs individuales, videos/audios locales o archivo .txt batch."""
from __future__ import annotations
import logging
import tempfile
from pathlib import Path
import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TextColumn
from distiller.config import get_settings
from distiller.downloader import download_audio, normalize_local_path, is_local_media_file
from distiller.transcriber import transcribe, check_ffmpeg, unload_model
from distiller.analyzer import analyze, check_ollama
from distiller.storage import save_output
from distiller.schemas import DistillerOutput, AnalysisResult
from distiller.usage import print_usage_stats

app = typer.Typer(
    name="distiller",
    help="🧪 social-video-distiller — Transcribe y analiza críticamente videos de RRSS y archivos locales.",
    add_completion=False,
    rich_markup_mode="rich",
)
console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


def _read_sources(source: str) -> list[str]:
    # Primero verificar si es ruta local normalizada
    local_p = normalize_local_path(source)
    if local_p and local_p.is_file():
        if local_p.suffix.lower() == ".txt":
            lines = local_p.read_text(encoding="utf-8").splitlines()
            return [l.strip() for l in lines if l.strip() and not l.startswith("#")]
        # Es un archivo multimedia local individual
        return [str(local_p)]

    return [source.strip()]


def _process_single_source(source: str, settings, skip_analysis: bool = False) -> Path | None:
    with tempfile.TemporaryDirectory(prefix="distiller_") as tmpdir:
        tmpdir_path = Path(tmpdir)

        is_local = is_local_media_file(source)
        task_desc = "Extrayendo audio de archivo local..." if is_local else "Descargando audio..."

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task(task_desc, total=None)
            try:
                metadata = download_audio(source, tmpdir_path, settings)
            except RuntimeError as exc:
                console.print(f"[red]✗ Error al procesar audio:[/red] {exc}")
                return None

        if metadata.audio_path is None:
            console.print("[red]✗ No se encontró archivo de audio[/red]")
            return None

        prefix = "Audio extraído" if is_local else "Descargado"
        console.print(
            f"[green]✓[/green] {prefix}: [bold]{metadata.title}[/bold] "
            f"({metadata.platform}, {metadata.duration_seconds:.0f}s)"
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("Transcribiendo con Whisper...", total=None)
            try:
                transcription = transcribe(metadata.audio_path, settings)
            except RuntimeError as exc:
                console.print(f"[red]✗ Error transcribiendo:[/red] {exc}")
                return None

        console.print(
            f"[green]✓[/green] Transcrito: {len(transcription.text)} chars, "
            f"idioma={transcription.language} ({transcription.language_probability:.0%})"
        )

    # El archivo de audio temporal ya se limpió al salir del contexto

    if skip_analysis:
        analysis = AnalysisResult(
            verdict="Análisis omitido por --skip-analysis",
            model_used="ninguno",
        )
        console.print("[yellow]⚠[/yellow] Análisis LLM omitido")
    else:
        unload_model()
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("Analizando con LLM...", total=None)
            analysis = analyze(metadata, transcription, settings)
        console.print(f"[green]✓[/green] Análisis: puntuación {analysis.score}/10")

    output = DistillerOutput(
        metadata=metadata,
        transcription=transcription,
        analysis=analysis,
    )
    output_path = save_output(output, settings.output_dir)
    output.output_path = output_path
    console.print(f"[bold green]✨ Guardado:[/bold green] {output_path}")
    return output_path


@app.command()
def main(
    source: str = typer.Argument(
        ...,
        help="URL del video, ruta a un archivo de video/audio local (MP4, MKV, MP3, etc.) o archivo .txt con fuentes.",
    ),
    model: str = typer.Option(
        None,
        "--model",
        "-m",
        help="Modelo Ollama a utilizar (default: gemma3:12b o desde .env).",
    ),
    whisper_model: str = typer.Option(
        None,
        "--whisper-model",
        "-w",
        help="Modelo faster-whisper (large-v3, turbo, distil-large-v3, etc.).",
    ),
    output_dir: Path = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Directorio donde guardar los archivos Markdown generados.",
    ),
    cookies_from_browser: str = typer.Option(
        None,
        "--cookies-from-browser",
        help="Navegador del cual cargar cookies (brave, chrome, firefox, edge).",
    ),
    cookies_file: str = typer.Option(
        None,
        "--cookies-file",
        help="Ruta a un archivo cookies.txt.",
    ),
    skip_analysis: bool = typer.Option(
        False,
        "--skip-analysis",
        help="Omitir el análisis con LLM y solo generar transcripción + metadata.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Modo detallado con logs de depuración.",
    ),
) -> None:
    """🧪 CLI de social-video-distiller."""
    _setup_logging(verbose)

    overrides = {}
    if model:
        overrides["ollama_model"] = model
    if whisper_model:
        overrides["whisper_model"] = whisper_model
    if output_dir:
        overrides["output_dir"] = output_dir
    if cookies_from_browser:
        overrides["cookies_from_browser"] = cookies_from_browser
    if cookies_file:
        overrides["cookies_file"] = cookies_file

    settings = get_settings(**overrides)

    if source.strip().lower() == "stats":
        print_usage_stats(settings.output_dir, console)
        return

    try:
        check_ffmpeg()
    except RuntimeError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if not skip_analysis:
        if not check_ollama(settings):
            console.print("[yellow]Advertencia: Ollama no respondió en su endpoint.[/yellow]")

    sources = _read_sources(source)
    if not sources:
        console.print("[red]No se encontraron fuentes para procesar.[/red]")
        raise typer.Exit(code=1)

    console.print(f"[bold]Procesando {len(sources)} elemento(s)...[/bold]\n")

    success_count = 0
    for i, s in enumerate(sources, 1):
        if len(sources) > 1:
            console.print(f"[bold blue]━━━ [{i}/{len(sources)}] {s} ━━━[/bold blue]")
        res = _process_single_source(s, settings, skip_analysis=skip_analysis)
        if res:
            success_count += 1
        console.print()

    console.print(f"[bold]Resumen:[/bold] {success_count}/{len(sources)} procesados con éxito.")


if __name__ == "__main__":
    app()
