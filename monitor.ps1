# 实时监控训练进度
while ($true) {
    Clear-Host
    Write-Host "===== 训练进度监控 =====" -ForegroundColor Cyan
    Write-Host "时间: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Yellow
    
    # 检查进程
    $proc = Get-Process python -ErrorAction SilentlyContinue | Where-Object {$_.WorkingSet -gt 1GB}
    if ($proc) {
        Write-Host "`n✓ 训练进程运行中" -ForegroundColor Green
        Write-Host "  PID: $($proc.Id)" -ForegroundColor White
        Write-Host "  内存: $([math]::Round($proc.WorkingSet/1MB, 1)) MB" -ForegroundColor White
    } else {
        Write-Host "`n✗ 未找到训练进程" -ForegroundColor Red
    }
    
    # 检查检查点
    $ckpt = Get-ChildItem "checkpoints\picl*.pth" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($ckpt) {
        $age = (Get-Date) - $ckpt.LastWriteTime
        Write-Host "`n✓ 最新检查点: $($ckpt.Name)" -ForegroundColor Green
        Write-Host "  大小: $([math]::Round($ckpt.Length/1MB, 1)) MB" -ForegroundColor White
        Write-Host "  更新: $([math]::Round($age.TotalSeconds))秒前" -ForegroundColor White
    }
    
    # 检查数据
    $real = (Get-ChildItem "data\real\*.npz" -ErrorAction SilentlyContinue).Count
    $synth = (Get-ChildItem "data\synthetic\*.npz" -ErrorAction SilentlyContinue).Count
    Write-Host "`n数据文件:" -ForegroundColor Yellow
    Write-Host "  真实: $real 个" -ForegroundColor White
    Write-Host "  合成: $synth 个" -ForegroundColor White
    
    Write-Host "`n===== Ctrl+C 停止监控 =====" -ForegroundColor Cyan
    Start-Sleep -Seconds 5
}
