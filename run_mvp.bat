@echo off
call C:\ML_Workspace\venv\Scripts\activate.bat
cd /d %~dp0
set D=--iters 5000 --eval-every 1000

for %%F in (delft jakarta) do (
  for %%S in (0 1) do (
    python 07_train_detector.py --fold %%F --arm imagenet --seed %%S %D% || goto :err
    python 07_train_detector.py --fold %%F --arm imagenet_neg --seed %%S %D% || goto :err
  )
)

python 06_swav_pretrain.py --fold delft || goto :err
python 06_swav_pretrain.py --fold jakarta || goto :err

for %%F in (delft jakarta) do (
  for %%S in (0 1) do (
    python 07_train_detector.py --fold %%F --arm swav --seed %%S %D% || goto :err
  )
)

python 09_evaluate.py || goto :err
echo ALL DONE
goto :eof

:err
echo FAILED - fix the error and run this file again. Finished runs are skipped.
exit /b 1
