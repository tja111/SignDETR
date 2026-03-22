from data import DETRData
from model import DETR
from loss import DETRLoss, HungarianMatcher
from torch.utils.data import DataLoader 
from torch import optim, load, save
from colorama import Fore  
from utils.logger import get_logger
from utils.rich_handlers import TrainingHandler, rich_training_context
import sys 
import torch
from utils.boxes import stacker
import time
import os
import argparse

WORD_CLASSES = [
    "Hello", "Help", "Iloveyou", "My_Name_IS",
    "No", "Please", "Sorry", "ThankYou", "Where", "Yes"
]

if __name__ == '__main__': 
    parser = argparse.ArgumentParser(description="Train SignDETR")
    parser.add_argument("--mode", choices=["alphabet", "words"], default="alphabet")
    args = parser.parse_args()

    # Initialize logger and handlers
    logger = get_logger("training")
    logger.print_banner()
    total_start_time = time.time()
    
    # Setup device - use GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"🖥️ Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        torch.backends.cudnn.benchmark = True
    
    # Training knobs (override with env vars if needed)
    batch_size = int(os.getenv("BATCH_SIZE", "8"))
    grad_accum_steps = int(os.getenv("GRAD_ACCUM_STEPS", "1"))
    test_every = int(os.getenv("TEST_EVERY", "5"))
    epochs = int(os.getenv("EPOCHS", "100"))
    early_patience = int(os.getenv("EARLY_STOP_PATIENCE", "7"))
    early_min_delta = float(os.getenv("EARLY_STOP_MIN_DELTA", "0.0"))
    freeze_backbone_epochs = int(os.getenv("FREEZE_BACKBONE_EPOCHS", "5"))
    default_workers = "0" if os.name == "nt" else "4"
    num_workers = int(os.getenv("NUM_WORKERS", default_workers))
    prefetch_factor = int(os.getenv("PREFETCH_FACTOR", "2"))
    persistent_workers = num_workers > 0

    if args.mode == "words":
        num_classes = len(WORD_CLASSES)
        train_dir = "data/words/train"
        test_dir = "data/words/test"
        best_path = "checkpoints/words/best_model.pt"
        final_path = "checkpoints/words/words_model.pt"
        checkpoint_prefix = "checkpoints/words/words"
    else:
        num_classes = 26
        train_dir = "data/train"
        test_dir = "data/test"
        best_path = "checkpoints/best_alphabet_model.pt"
        final_path = "checkpoints/alphabet_model.pt"
        checkpoint_prefix = "checkpoints/alphabet"
    weights= {'class_weighting': 1, 'bbox_weighting': 5, 'giou_weighting': 2}

    train_dataset = DETRData(train_dir)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        collate_fn=stacker,
        drop_last=True,
        pin_memory=True if torch.cuda.is_available() else False,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=persistent_workers,
    )

    test_dataset = DETRData(test_dir, train=False)
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        collate_fn=stacker,
        drop_last=True,
        pin_memory=True if torch.cuda.is_available() else False,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=persistent_workers,
    )

    model = DETR(num_classes=num_classes)
    model = model.to(device)
    model.log_model_info()
    model.train() 

    opt = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, len(train_dataloader)*30, T_mult=2)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    matcher = HungarianMatcher(weights)
    criterion = DETRLoss(num_classes=num_classes, matcher=matcher, weight_dict=weights, eos_coef=0.1)
    criterion = criterion.to(device)  # Move loss function to GPU

    train_batches = len(train_dataloader)
    test_batches = len(test_dataloader)
    
    # Log training configuration
    training_config = {
        "Total Epochs": epochs,
        "Mode": args.mode,
        "Num Classes": num_classes,
        "Train Dir": train_dir,
        "Test Dir": test_dir,
        "Final Checkpoint": final_path,
        "Batch Size": batch_size,
        "Train Batches": train_batches,
        "Test Batches": test_batches,
        "Learning Rate": 1e-4,
        "Optimizer": "Adam",
        "Scheduler": "CosineAnnealingWarmRestarts",
        "Grad Accum Steps": grad_accum_steps,
        "Test Every (epochs)": test_every,
        "Early Stop Patience": early_patience,
        "Freeze Backbone (epochs)": freeze_backbone_epochs,
        "Num Workers": num_workers,
        "Prefetch Factor": prefetch_factor
    }
    logger.print_table("🏋️ Training Configuration", list(training_config.keys()), [list(training_config.values())])

    def _summarize_targets(targets):
        summary = []
        for t in targets:
            item = {}
            for k, v in t.items():
                if isinstance(v, torch.Tensor):
                    item[k] = list(v.shape)
                else:
                    item[k] = type(v).__name__
            summary.append(item)
        return summary
    
    def _set_backbone_trainable(is_trainable: bool):
        for p in model.backbone.parameters():
            p.requires_grad = is_trainable

    # Freeze backbone for initial epochs to speed up convergence
    if freeze_backbone_epochs > 0:
        _set_backbone_trainable(False)

    best_val_loss = float("inf")
    early_stop_count = 0

    # Start training with rich context
    with rich_training_context() as training_handler:
        for epoch in range(epochs): 
            if freeze_backbone_epochs > 0 and epoch == freeze_backbone_epochs:
                _set_backbone_trainable(True)
            with training_handler.create_training_progress() as epoch_progress:
                epoch_task = epoch_progress.add_task(f"[bold blue] Progress {epoch+1}/{epochs}", train_loss=0.0, test_loss=0.0, total=train_batches)
                # Training phase
                model.train()
                train_epoch_loss = 0.0 
            
                # Create progress bar for current epoch
                opt.zero_grad(set_to_none=True)
                for batch_idx, batch in enumerate(train_dataloader): 
                    X, y = batch
                    X = X.to(device)  # Move input to GPU
                    # Move targets to GPU
                    y = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in y]
                    try: 
                        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                            yhat = model(X) 
                            loss_dict = criterion(yhat, y) 
                            weight_dict = criterion.weight_dict
                            
                            # Ensure we sum exactly over the expected weighted keys, and keep tensor dtype
                            losses = loss_dict['labels']['loss_ce']*weight_dict['class_weighting'] + loss_dict['boxes']['loss_bbox']*weight_dict['bbox_weighting'] + loss_dict['boxes']['loss_giou']*weight_dict['giou_weighting']
                        
                        # Calculate loss 
                        train_epoch_loss += losses.item() 

                        loss_scaled = losses / max(1, grad_accum_steps)
                        if torch.cuda.is_available():
                            scaler.scale(loss_scaled).backward()
                        else:
                            loss_scaled.backward()

                        if (batch_idx + 1) % max(1, grad_accum_steps) == 0:
                            if torch.cuda.is_available():
                                scaler.step(opt)
                                scaler.update()
                            else:
                                opt.step()
                            opt.zero_grad(set_to_none=True)
                        
                        # Update progress
                        epoch_progress.update(epoch_task, advance=1, train_loss=round(train_epoch_loss/train_batches,5))
                        
                    except Exception as e: 
                        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
                            logger.error(f"CUDA OOM at epoch {epoch}, batch {batch_idx}. Try lowering BATCH_SIZE or GRAD_ACCUM_STEPS.")
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        else:
                            logger.error(f"Training error at epoch {epoch}, batch {batch_idx}: {str(e)}")
                        logger.error(f"Batch targets summary: {str(_summarize_targets(y))}")
                        sys.exit()
            
                # Progress lr 
                scheduler.step()
            
                # Test phase (every N epochs)
                if test_every > 0 and ((epoch + 1) % test_every == 0 or epoch == epochs - 1):
                    model.eval()
                    test_epoch_loss = 0.0
                    with torch.no_grad():
                        for batch_idx, batch in enumerate(test_dataloader):
                            X, y = batch
                            X = X.to(device)  # Move input to GPU
                            # Move targets to GPU
                            y = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in y]
                            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                                yhat = model(X)
                                loss_dict = criterion(yhat, y) 
                                weight_dict = criterion.weight_dict
                                losses = loss_dict['labels']['loss_ce']*weight_dict['class_weighting'] + loss_dict['boxes']['loss_bbox']*weight_dict['bbox_weighting'] + loss_dict['boxes']['loss_giou']*weight_dict['giou_weighting']
                            
                            # Calculate loss 
                            test_epoch_loss += losses.item() 
                            epoch_progress.update(epoch_task, advance=0, test_loss=round(test_epoch_loss/test_batches,5))

                    avg_val_loss = test_epoch_loss / max(1, test_batches)
                    if avg_val_loss + early_min_delta < best_val_loss:
                        best_val_loss = avg_val_loss
                        early_stop_count = 0
                        save(model.state_dict(), best_path)
                        training_handler.save_checkpoint_status(best_path, epoch)
                    else:
                        early_stop_count += 1
                        if early_stop_count >= early_patience:
                            logger.info(f"🛑 Early stopping at epoch {epoch+1}. Best val loss: {best_val_loss:.5f}")
                            break
                
                # Save checkpoints
                if epoch % 10 == 0 and epoch != 0: 
                    checkpoint_path = f"{checkpoint_prefix}_{epoch}_model.pt"
                    save(model.state_dict(), checkpoint_path)
                    training_handler.save_checkpoint_status(checkpoint_path, epoch)

            if early_stop_count >= early_patience:
                break
            
    # Final save
    save(model.state_dict(), final_path)
    total_seconds = time.time() - total_start_time
    logger.info(f"⏱️ Total training time: {total_seconds/60:.2f} minutes")