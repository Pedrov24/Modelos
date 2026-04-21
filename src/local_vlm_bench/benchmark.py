from __future__ import annotations

import argparse
import traceback
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from .config import AppConfig, load_config
from .environment import collect_environment_snapshot
from .image_utils import discover_images, load_image
from .logging_utils import ensure_directory, make_run_id, write_csv, write_json
from .metrics import PerformanceMonitor, bytes_to_gb, cleanup_memory, resolve_gpu_index
from .model_utils import estimate_model_size_bytes
from .runners import build_runner
from .types import BenchmarkRecord, StageMetrics


def build_argument_parser() -> argparse.ArgumentParser:
    """Define a CLI minima para trocar config, imagens e limites sem editar codigo."""
    parser = argparse.ArgumentParser(
        description="Benchmark local de modelos Hugging Face do tipo image-to-text."
    )
    parser.add_argument(
        "--config",
        default="config/models.json",
        help="Caminho para o arquivo JSON de configuracao.",
    )
    parser.add_argument(
        "--images-dir",
        help="Sobrescreve o diretorio de imagens definido no JSON.",
    )
    parser.add_argument(
        "--output-dir",
        help="Sobrescreve o diretorio de CSV.",
    )
    parser.add_argument(
        "--log-dir",
        help="Sobrescreve o diretorio de JSON.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        help="Limita o numero de imagens processadas.",
    )
    return parser


def main() -> int:
    """Ponto de entrada do benchmark: carrega a configuracao, executa e imprime o resumo."""
    parser = build_argument_parser()
    args = parser.parse_args()

    config = load_config(args.config)
    apply_cli_overrides(config=config, args=args)

    csv_path, json_path, summary = run_benchmark(config)

    print("")
    print("Resumo final")
    print(f"- run_id: {summary['run_id']}")
    print(f"- modelos: {summary['model_count']}")
    print(f"- imagens: {summary['image_count']}")
    print(f"- linhas no CSV: {summary['record_count']}")
    print(f"- sucessos: {summary['success_count']}")
    print(f"- falhas: {summary['failure_count']}")
    print(f"- csv: {csv_path}")
    print(f"- json: {json_path}")
    return 0


def apply_cli_overrides(config: AppConfig, args: argparse.Namespace) -> None:
    """Permite sobrescrever a configuracao do JSON em uma execucao isolada."""
    if args.images_dir:
        config.benchmark.image_dir = args.images_dir
    if args.output_dir:
        config.benchmark.output_dir = args.output_dir
    if args.log_dir:
        config.benchmark.log_dir = args.log_dir
    if args.max_images is not None:
        config.benchmark.max_images = args.max_images


def run_benchmark(config: AppConfig) -> tuple[Path, Path, dict[str, Any]]:
    """Executa o ciclo completo de benchmark para todos os modelos e imagens."""
    run_id = make_run_id()
    output_dir = ensure_directory(config.benchmark.output_dir)
    log_dir = ensure_directory(config.benchmark.log_dir)
    image_paths = discover_images(
        image_dir=config.benchmark.image_dir,
        recursive=config.benchmark.recursive,
        extensions=config.benchmark.extensions,
        max_images=config.benchmark.max_images,
    )
    if not image_paths:
        raise RuntimeError(
            f"Nenhuma imagem encontrada em {Path(config.benchmark.image_dir).resolve()}"
        )

    environment = collect_environment_snapshot()
    gpu_index = resolve_gpu_index()

    csv_rows: list[dict[str, Any]] = []
    # O JSON detalhado guarda contexto suficiente para reproduzir a execucao depois.
    detailed_log: dict[str, Any] = {
        "run_id": run_id,
        "config_path": str(config.config_path),
        "benchmark_settings": {
            "image_dir": str(Path(config.benchmark.image_dir).expanduser().resolve()),
            "output_dir": str(output_dir),
            "log_dir": str(log_dir),
            "prompt": config.benchmark.prompt,
            "max_images": config.benchmark.max_images,
            "extensions": config.benchmark.extensions,
            "recursive": config.benchmark.recursive,
            "monitor_interval_ms": config.benchmark.monitor_interval_ms,
        },
        "environment": environment,
        "models": [],
    }

    # Cada modelo roda contra o mesmo lote de imagens para facilitar comparacao.
    for model_spec in config.models:
        cleanup_memory(full_cuda_cleanup=config.benchmark.clear_cuda_cache_between_models)
        model_size_bytes, model_size_source = estimate_model_size_bytes(
            model_id=model_spec.model_id,
            revision=model_spec.revision,
        )

        model_log: dict[str, Any] = {
            "model_id": model_spec.model_id,
            "runner": model_spec.runner,
            "dtype": model_spec.dtype,
            "placement": model_spec.placement,
            "model_size_gb": bytes_to_gb(model_size_bytes),
            "model_size_source": model_size_source,
            "load": {},
            "records": [],
        }
        detailed_log["models"].append(model_log)

        runner = build_runner(
            runner_name=model_spec.runner,
            spec=model_spec,
            generation_defaults=config.generation_defaults,
        )
        load_metrics: StageMetrics | None = None

        try:
            # Medimos separadamente o custo de carregar o modelo na memoria.
            with PerformanceMonitor(
                interval_ms=config.benchmark.monitor_interval_ms,
                gpu_index=gpu_index,
            ) as monitor:
                runner.load()
            load_metrics = monitor.result()
            model_log["load"] = load_metrics.to_dict()
        except Exception as exc:
            error_message = f"Falha no carregamento: {exc}"
            model_log["load"] = {
                "error": error_message,
                "traceback": traceback.format_exc(),
            }
            csv_rows.append(
                build_record(
                    run_id=run_id,
                    model_id=model_spec.model_id,
                    runner=model_spec.runner,
                    image_path="",
                    device=str(runner.device),
                    cuda_available=torch.cuda.is_available(),
                    model_size_gb=bytes_to_gb(model_size_bytes),
                    model_size_source=model_size_source,
                    load_metrics=None,
                    inference_metrics=None,
                    image_load_time_s=None,
                    generated_text="",
                    error=error_message,
                    success=False,
                ).to_dict()
            )
            cleanup_runner(runner)
            continue

        for image_path in image_paths:
            prompt = runner.effective_prompt(config.benchmark.prompt)
            image, image_load_time_s, image_load_error = time_image_load(image_path)
            if image_load_error:
                record = build_record(
                    run_id=run_id,
                    model_id=model_spec.model_id,
                    runner=model_spec.runner,
                    image_path=str(image_path),
                    device=str(runner.device),
                    cuda_available=torch.cuda.is_available(),
                    model_size_gb=bytes_to_gb(model_size_bytes),
                    model_size_source=model_size_source,
                    load_metrics=load_metrics,
                    inference_metrics=None,
                    image_load_time_s=image_load_time_s,
                    generated_text="",
                    error=image_load_error,
                    success=False,
                )
                csv_rows.append(record.to_dict())
                model_log["records"].append(record.to_dict())
                continue

            # Antes da inferencia, limpamos residuos da execucao anterior para reduzir ruido.
            cleanup_memory(full_cuda_cleanup=False)
            try:
                # Aqui medimos apenas a etapa de geracao do texto para a imagem atual.
                with PerformanceMonitor(
                    interval_ms=config.benchmark.monitor_interval_ms,
                    gpu_index=gpu_index,
                ) as monitor:
                    output_text = runner.generate(
                        image=image,
                        image_path=image_path,
                        prompt=prompt,
                    )
                inference_metrics = monitor.result()
                record = build_record(
                    run_id=run_id,
                    model_id=model_spec.model_id,
                    runner=model_spec.runner,
                    image_path=str(image_path),
                    device=str(runner.device),
                    cuda_available=torch.cuda.is_available(),
                    model_size_gb=bytes_to_gb(model_size_bytes),
                    model_size_source=model_size_source,
                    load_metrics=load_metrics,
                    inference_metrics=inference_metrics,
                    image_load_time_s=image_load_time_s,
                    generated_text=output_text,
                    error="",
                    success=True,
                )
            except Exception as exc:
                record = build_record(
                    run_id=run_id,
                    model_id=model_spec.model_id,
                    runner=model_spec.runner,
                    image_path=str(image_path),
                    device=str(runner.device),
                    cuda_available=torch.cuda.is_available(),
                    model_size_gb=bytes_to_gb(model_size_bytes),
                    model_size_source=model_size_source,
                    load_metrics=load_metrics,
                    inference_metrics=None,
                    image_load_time_s=image_load_time_s,
                    generated_text="",
                    error=f"Falha na inferencia: {exc}",
                    success=False,
                )
                model_log.setdefault("errors", []).append(
                    {
                        "image_path": str(image_path),
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
            finally:
                image.close()

            csv_rows.append(record.to_dict())
            model_log["records"].append(record.to_dict())

        cleanup_runner(runner)

    csv_path = write_csv(
        csv_rows,
        output_dir / f"benchmark_{run_id}.csv",
    )
    json_path = write_json(
        detailed_log,
        log_dir / f"benchmark_{run_id}.json",
    )

    success_count = sum(1 for row in csv_rows if row["success"])
    failure_count = len(csv_rows) - success_count
    summary = {
        "run_id": run_id,
        "model_count": len(config.models),
        "image_count": len(image_paths),
        "record_count": len(csv_rows),
        "success_count": success_count,
        "failure_count": failure_count,
    }
    return csv_path, json_path, summary


def time_image_load(image_path: Path):
    """Carrega a imagem e registra o tempo gasto nessa etapa separadamente."""
    start = perf_counter()
    try:
        image = load_image(image_path)
        return image, round(perf_counter() - start, 4), ""
    except Exception as exc:
        return None, round(perf_counter() - start, 4), f"Falha ao carregar imagem: {exc}"


def build_record(
    run_id: str,
    model_id: str,
    runner: str,
    image_path: str,
    device: str,
    cuda_available: bool,
    model_size_gb: float | None,
    model_size_source: str,
    load_metrics: StageMetrics | None,
    inference_metrics: StageMetrics | None,
    image_load_time_s: float | None,
    generated_text: str,
    error: str,
    success: bool,
) -> BenchmarkRecord:
    """Normaliza os resultados em um formato unico para CSV e log JSON."""
    return BenchmarkRecord(
        run_id=run_id,
        model_id=model_id,
        runner=runner,
        image_path=image_path,
        device=device,
        cuda_available=cuda_available,
        model_size_gb=model_size_gb,
        model_size_source=model_size_source,
        load_time_s=load_metrics.elapsed_s if load_metrics else None,
        image_load_time_s=image_load_time_s,
        inference_time_s=inference_metrics.elapsed_s if inference_metrics else None,
        load_peak_vram_mb=load_metrics.peak_vram_mb if load_metrics else None,
        load_delta_vram_mb=load_metrics.delta_vram_mb if load_metrics else None,
        inference_peak_vram_mb=inference_metrics.peak_vram_mb if inference_metrics else None,
        inference_delta_vram_mb=inference_metrics.delta_vram_mb if inference_metrics else None,
        load_peak_ram_mb=load_metrics.peak_ram_mb if load_metrics else None,
        load_delta_ram_mb=load_metrics.delta_ram_mb if load_metrics else None,
        inference_peak_ram_mb=inference_metrics.peak_ram_mb if inference_metrics else None,
        inference_delta_ram_mb=inference_metrics.delta_ram_mb if inference_metrics else None,
        torch_load_peak_allocated_mb=(
            load_metrics.torch_peak_allocated_mb if load_metrics else None
        ),
        torch_load_peak_reserved_mb=(
            load_metrics.torch_peak_reserved_mb if load_metrics else None
        ),
        torch_inference_peak_allocated_mb=(
            inference_metrics.torch_peak_allocated_mb if inference_metrics else None
        ),
        torch_inference_peak_reserved_mb=(
            inference_metrics.torch_peak_reserved_mb if inference_metrics else None
        ),
        load_monitor_errors=load_metrics.monitor_errors if load_metrics else [],
        inference_monitor_errors=(
            inference_metrics.monitor_errors if inference_metrics else []
        ),
        generated_text=generated_text,
        error=error,
        success=success,
    )


def cleanup_runner(runner) -> None:
    """Libera referencias do runner e tenta devolver memoria ao processo."""
    try:
        runner.unload()
    finally:
        cleanup_memory(full_cuda_cleanup=True)
