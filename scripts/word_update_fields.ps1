# Update all fields (table of contents, caption numbers) in a .docx with Microsoft Word, save it, and export a PDF.
# Usage: powershell -File scripts/word_update_fields.ps1 -Docx report\X.docx [-Pdf report\X.pdf]
# Prints the page where Section 1 starts and the page where "References" starts, so the body length can be checked.
param([Parameter(Mandatory = $true)][string]$Docx, [string]$Pdf = "")
$path = (Resolve-Path $Docx).Path
if (-not $Pdf) { $Pdf = [IO.Path]::ChangeExtension($path, ".pdf") } else { $Pdf = [IO.Path]::GetFullPath($Pdf) }
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($path, $false, $false)
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Fields.Update() | Out-Null
    $doc.Save()
    $doc.ExportAsFixedFormat($Pdf, 17)   # 17 = PDF
    $total = $doc.ComputeStatistics(2)   # 2 = pages
    $start = $null; $refs = $null
    foreach ($p in $doc.Paragraphs) {
        $style = $p.Style.NameLocal
        $t = $p.Range.Text.Trim()
        if ($style -like "Heading 1*" -or $style -like "*1") {
            if (-not $start -and $t -like "1*Introduction*") { $start = $p.Range.Information(3) }
            if (-not $refs -and $t -eq "References") { $refs = $p.Range.Information(3) }
        }
    }
    "pages_total=$total section1_page=$start references_page=$refs body_pages=$($refs - $start)"
    $doc.Close()
} finally { $word.Quit() }
