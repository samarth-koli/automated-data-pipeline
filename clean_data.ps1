Write-Host "🧹 Removing SQLite DB and data subfolders…" -ForegroundColor Yellow

# Delete the SQLite database file
Remove-Item -Path "data\pipeline.db" -Force -ErrorAction SilentlyContinue

# Remove everything under data\raw, data\cleaned, data\processed, and logs
Get-ChildItem -Path "data\raw","data\cleaned","data\processed","logs" -Recurse -Force | 
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "✅ Data cleared." -ForegroundColor Green
