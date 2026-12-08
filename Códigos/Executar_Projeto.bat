@echo off
chcp 65001 > nul
echo ========================================================
echo   EXECUCAO AUTOMATICA - EDUCACAO PARAIBA (K-MEANS/WARD)
echo ========================================================
echo.

echo [1/5] Rodando tratamento e K-Means (feche o grafico para continuar)...
python "RP tratamento+kmeans.py"
if %errorlevel% neq 0 goto erro

echo.
echo [2/5] Rodando grafico de Cotovelo e Silhueta...
python "grafico cotovelo e silhueta.py"

echo.
echo [3/5] Rodando grafico Antes x Depois do K-Means...
python "graficos antesxdepos kmeans.py"

echo.
echo [4/5] Rodando Clusterizacao Hierarquica (Ward)...
python "RP Ward.py"

echo.
echo [5/5] Rodando Dendrograma e etapas de fusao...
python dendograma.py

echo.
echo ========================================================
echo   PROCESSO CONCLUIDO COM SUCESSO!
echo ========================================================
pause
exit

:erro
echo.
echo [ERRO] Falha na etapa inicial. Verifique se os 5 CSVs estao nesta pasta.
pause
