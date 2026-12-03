# ============================================================
# Fine-Tuned Art Style Transfer
# ============================================================

$ErrorActionPreference = "Stop"

Write-Host "Starting EfficientNet-B3 3-phase training..." -ForegroundColor Cyan
Write-Host "This will run 5 epochs per phase for a total of 15 epochs." -ForegroundColor Cyan

Push-Location backend
python -m training.train_art_classifier --data "..\dataset" --output "training\checkpoints\efficientnet_art.pth" --cap-per-class 500 --min-per-class 400 --epochs-phase1 5 --epochs-phase2 5 --epochs-phase3 5 --batch-size 32 --image-size 224 --dropout 0.4
Pop-Location

Write-Host "Training complete!" -ForegroundColor Green
