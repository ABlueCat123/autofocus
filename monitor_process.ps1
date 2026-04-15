# 监控新数据处理进度
while ($true) {
    Clear-Host
    Write-Host "===== 数据处理进度监控 =====" -ForegroundColor Cyan
    Write-Host "时间: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Yellow
    
    # 检查输出文件数
    $files = Get-ChildItem "E:\data\*.npz" -ErrorAction SilentlyContinue
    $count = $files.Count
    $total = 1604
    
    Write-Host "`n处理进度:" -ForegroundColor Green
    Write-Host "  已完成: $count / $total" -ForegroundColor White
    Write-Host "  百分比: $([math]::Round($count/$total*100, 1))%" -ForegroundColor White
    
    # 计算速度
    if ($count -gt 0) {
        $proc = Get-Process | Where-Object {$_.MainWindowTitle -like "*process_new_data*" -or $_.CommandLine -like "*process_new_data*"}
        if ($proc) {
            Write-Host "  进程PID: $($proc.Id)" -ForegroundColor White
            Write-Host "  内存: $([math]::Round($proc.WorkingSet/1MB, 1)) MB" -ForegroundColor White
        }
    }
    
    # 显示最新几个文件
    if ($count -gt 0) {
        $latest = $files | Sort-Object LastWriteTime -Descending | Select-Object -First 3
        Write-Host "`n最新生成的文件:" -ForegroundColor Green
        foreach ($f in $latest) {
            $age = (Get-Date) - $f.LastWriteTime
            Write-Host "  $($f.Name) ($([math]::Round($age.TotalSeconds))秒前)" -ForegroundColor White
        }
    }
    
    if ($count -ge $total) {
        Write-Host "`n✓ 所有数据处理完成!" -ForegroundColor Green
        break
    }
    
    Write-Host "`n===== Ctrl+C 停止监控 =====" -ForegroundColor Cyan
    Start-Sleep -Seconds 10
}
