import argparse
import os
import time

from enxame.training.dataset import load_dataset_texts, prepare_dataset


def next_epoch(checkpoint: dict) -> int:
    """Calcula a próxima época a executar a partir de um checkpoint salvo."""
    epoch = checkpoint.get("epoch")
    if epoch is None:
        return 0
    return int(epoch) + 1


def epoch_delay_seconds() -> float:
    """Pausa opcional entre épocas (diagnóstico/teste de interrupção)."""
    raw = os.environ.get("ENXAME_PILOT_EPOCH_DELAY_SECONDS", "").strip()
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enxame distributed PyTorch pilot")
    parser.add_argument("--checkpoint-dir", default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-length", type=int, default=32)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--dataset-db", default="data/enxame.sqlite3")
    parser.add_argument("--dataset-id", default="")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--job-id", default="")
    parser.add_argument("--node-id", default="")
    parser.add_argument("--coordinator-url", default="http://127.0.0.1:8000")
    parser.add_argument("--resume", default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    try:
        import torch
        import torch.distributed as dist
    except ImportError as error:
        raise SystemExit("PyTorch não está instalado") from error

    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise SystemExit("Execute com torchrun. RANK e WORLD_SIZE são obrigatórios.")

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    master_port = os.environ.get("MASTER_PORT", "29500")

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://{master_addr}:{master_port}",
        rank=rank,
        world_size=world_size,
    )

    print(
        f"Enxame piloto iniciado: rank={rank}, world_size={world_size}, "
        f"backend={backend}",
        flush=True,
    )

    try:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        if args.synthetic:
            from transformers import GPT2Config, GPT2LMHeadModel

            config = GPT2Config(
                vocab_size=1024,
                n_positions=args.seq_length,
                n_embd=128,
                n_layer=2,
                n_head=4,
            )
            model = GPT2LMHeadModel(config)
        else:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(args.model)

        print(f"rank={rank} modelo carregado", flush=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        if torch.cuda.is_available():
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            model = FSDP(model)
            model_config = model.module.config
        else:
            from torch.nn.parallel import DistributedDataParallel as DDP

            model = DDP(model)
            model_config = model.module.config

        max_positions = getattr(model_config, "n_positions", None) or getattr(
            model_config, "max_position_embeddings", None
        )
        if max_positions and args.seq_length > int(max_positions):
            raise ValueError(
                f"seq_length={args.seq_length} excede o contexto do modelo "
                f"({int(max_positions)})"
            )

        print(
            f"rank={rank} runtime={type(model).__name__} device={device}",
            flush=True,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
        os.makedirs(args.checkpoint_dir, exist_ok=True)

        if torch.cuda.is_available():
            pin_memory = True
        else:
            pin_memory = False

        prepared = None
        dataset_info: dict = {}
        train_loader = None
        validation_loader = None
        train_sampler = None

        if not args.synthetic:
            from torch.utils.data import DataLoader, Dataset, DistributedSampler
            from transformers import AutoTokenizer

            class WindowDataset(Dataset):
                def __init__(self, windows):
                    self.windows = windows
                    self.seq_length = args.seq_length

                def __len__(self) -> int:
                    return len(self.windows)

                def __getitem__(self, index: int) -> dict:
                    window = self.windows[index]
                    input_ids = torch.tensor(window.input_ids, dtype=torch.long)
                    labels = torch.tensor(window.labels(), dtype=torch.long)
                    attention_mask = torch.tensor(
                        window.attention_mask(), dtype=torch.long
                    )
                    return {
                        "input_ids": input_ids,
                        "labels": labels,
                        "attention_mask": attention_mask,
                    }

            texts = load_dataset_texts(args.dataset_db, args.dataset_id)
            tokenizer = AutoTokenizer.from_pretrained(args.model)
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token
            pad_token_id = tokenizer.pad_token_id
            if pad_token_id is None:
                pad_token_id = tokenizer.eos_token_id or 0
            prepared = prepare_dataset(
                texts,
                tokenizer,
                args.seq_length,
                validation_fraction=args.validation_fraction,
                pad_token_id=pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            dataset_info = {
                "dataset_id": args.dataset_id,
                "dataset_documents": len(texts),
                "dataset_tokens": prepared.total_tokens,
                "train_tokens": prepared.train_tokens,
                "validation_tokens": prepared.validation_tokens,
                "train_windows": len(prepared.train_windows),
                "validation_windows": len(prepared.validation_windows),
                "validation_fraction": args.validation_fraction,
                "seed": args.seed,
            }
            print(
                f"rank={rank} dataset real: documentos={len(texts)} "
                f"tokens={prepared.total_tokens} treino_tokens={prepared.train_tokens} "
                f"validacao_tokens={prepared.validation_tokens} "
                f"janelas_treino={len(prepared.train_windows)} "
                f"janelas_validacao={len(prepared.validation_windows)} "
                f"seq_length={args.seq_length} "
                f"validation_fraction={args.validation_fraction}",
                flush=True,
            )
            train_dataset = WindowDataset(prepared.train_windows)
            validation_dataset = WindowDataset(prepared.validation_windows)
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=args.seed,
            )
            validation_sampler = DistributedSampler(
                validation_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                seed=args.seed,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                sampler=train_sampler,
                pin_memory=pin_memory,
            )
            validation_loader = DataLoader(
                validation_dataset,
                batch_size=args.batch_size,
                sampler=validation_sampler,
                pin_memory=pin_memory,
            )

        starting_epoch = 0
        if args.resume:
            checkpoint = torch.load(args.resume, map_location=device)
            if torch.cuda.is_available():
                model.load_state_dict(checkpoint["model"])
            else:
                model.module.load_state_dict(checkpoint["model"])
            optimizer_state = checkpoint.get("optimizer")
            if optimizer_state:
                optimizer.load_state_dict(optimizer_state)
            starting_epoch = next_epoch(checkpoint)
            print(
                f"rank={rank} retomou checkpoint={args.resume} "
                f"proxima_epoch={starting_epoch}",
                flush=True,
            )

        def global_loss_totals(loss_sum: float, token_count: float) -> tuple[float, float]:
            if world_size <= 1:
                return loss_sum, token_count
            sum_tensor = torch.tensor(
                [loss_sum], dtype=torch.float64, device=device
            )
            count_tensor = torch.tensor(
                [token_count], dtype=torch.float64, device=device
            )
            dist.all_reduce(sum_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
            return float(sum_tensor.item()), float(count_tensor.item())

        delay_seconds = epoch_delay_seconds()
        last_train_loss: float | None = None
        last_validation_loss: float | None = None
        last_epoch: int | None = None
        last_step = 0

        for epoch in range(starting_epoch, args.epochs):
            started = time.perf_counter()
            if args.synthetic:
                input_ids = torch.randint(
                    0,
                    model_config.vocab_size,
                    (args.batch_size, args.seq_length),
                    device=device,
                )
                optimizer.zero_grad(set_to_none=True)
                outputs = model(input_ids=input_ids, labels=input_ids)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                train_loss = float(loss.item())
                validation_loss = None
                train_batches = 1
            else:
                model.train()
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                train_sum = 0.0
                train_count = 0.0
                train_batches = 0
                for batch in train_loader:
                    batch = {
                        key: value.to(device) for key, value in batch.items()
                    }
                    optimizer.zero_grad(set_to_none=True)
                    outputs = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )
                    loss = outputs.loss
                    loss.backward()
                    optimizer.step()
                    valid_tokens = max(
                        int((batch["labels"] != -100).sum().item()), 1
                    )
                    train_sum += float(loss.detach().item()) * valid_tokens
                    train_count += valid_tokens
                    train_batches += 1
                train_sum, train_count = global_loss_totals(train_sum, train_count)
                train_loss = train_sum / max(train_count, 1.0)

                model.eval()
                validation_sum = 0.0
                validation_count = 0.0
                with torch.no_grad():
                    for batch in validation_loader:
                        batch = {
                            key: value.to(device) for key, value in batch.items()
                        }
                        outputs = model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            labels=batch["labels"],
                        )
                        valid_tokens = max(
                            int((batch["labels"] != -100).sum().item()), 1
                        )
                        validation_sum += (
                            float(outputs.loss.detach().item()) * valid_tokens
                        )
                        validation_count += valid_tokens
                validation_sum, validation_count = global_loss_totals(
                    validation_sum, validation_count
                )
                validation_loss = (
                    validation_sum / validation_count
                    if validation_count > 0
                    else None
                )

            elapsed = time.perf_counter() - started
            last_train_loss = train_loss
            last_validation_loss = validation_loss
            last_epoch = epoch
            last_step = train_batches
            if validation_loss is None:
                print(
                    f"rank={rank} epoch={epoch} loss={train_loss:.6f} "
                    f"elapsed_seconds={elapsed:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"rank={rank} epoch={epoch} train_loss={train_loss:.6f} "
                    f"validation_loss={validation_loss:.6f} "
                    f"elapsed_seconds={elapsed:.3f}",
                    flush=True,
                )

            if rank == 0:
                checkpoint_path = os.path.join(args.checkpoint_dir, f"epoch-{epoch}.pt")
                model_state = (
                    model.state_dict()
                    if torch.cuda.is_available()
                    else model.module.state_dict()
                )
                checkpoint_payload = {
                    "epoch": epoch,
                    "loss": train_loss,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "world_size": world_size,
                    "seq_length": args.seq_length,
                    "model": model_state,
                    "optimizer": optimizer.state_dict(),
                }
                checkpoint_payload.update(dataset_info)
                torch.save(checkpoint_payload, checkpoint_path)
                print(f"rank={rank} checkpoint={checkpoint_path}", flush=True)

                if args.job_id:
                    try:
                        import httpx

                        message = "checkpoint criado"
                        if validation_loss is not None:
                            message += f"; validation_loss={validation_loss:.6f}"
                        with httpx.Client(timeout=30) as client:
                            client.post(
                                f"{args.coordinator_url}/v1/jobs/{args.job_id}/status",
                                data={
                                    "status": "running",
                                    "node_id": args.node_id,
                                    "rank": rank,
                                    "epoch": epoch,
                                    "step": train_batches,
                                    "loss": train_loss,
                                    "message": message,
                                },
                            )
                            with open(checkpoint_path, "rb") as checkpoint_file:
                                upload = client.post(
                                    f"{args.coordinator_url}/v1/checkpoints/upload",
                                    data={
                                        "job_id": args.job_id,
                                        "epoch": epoch,
                                        "rank": rank,
                                        "node_id": args.node_id,
                                    },
                                    files={"file": (os.path.basename(checkpoint_path), checkpoint_file, "application/octet-stream")},
                                )
                                upload.raise_for_status()
                                print("checkpoint enviado ao coordenador", flush=True)
                    except Exception as error:
                        print(f"Falha ao publicar checkpoint: {error}", flush=True)

            if delay_seconds > 0 and epoch + 1 < args.epochs:
                time.sleep(delay_seconds)

        if rank == 0 and args.job_id:
            try:
                import httpx

                final_epoch = (
                    last_epoch if last_epoch is not None else max(args.epochs - 1, 0)
                )
                message = "treinamento concluído"
                if last_validation_loss is not None:
                    message += f"; validation_loss={last_validation_loss:.6f}"
                with httpx.Client(timeout=30) as client:
                    client.post(
                        f"{args.coordinator_url}/v1/jobs/{args.job_id}/status",
                        data={
                            "status": "completed",
                            "node_id": args.node_id,
                            "rank": rank,
                            "epoch": final_epoch,
                            "step": last_step,
                            "loss": last_train_loss if last_train_loss is not None else 0.0,
                            "message": message,
                        },
                    )
            except Exception as error:
                print(f"Falha ao publicar conclusão do job: {error}", flush=True)

        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
