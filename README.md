# Codespace Introduction
This is our entry for the CS 4200 Artificial Intelligence Class Project. It is an application that reads stock history and helps a user decide what stocks to buy and how best to do it.
## How to run
Create a virtual environment for the directory:  
```
python -m venv .venv
```
In a virtual environment run:  
```
pip install -r requirements.txt
```
Finaly run:  
```
Steamlit run app.py
```
## app.py
Streamlit application that will contain all of the program logic. Streamlit is selected to simplify the task of creating the UI and putting more emphasis on the data processing

## data_loader.py
Contains the logic the project will need to take data from a user

## portfolio_input.py
Uses the stocks from the CSV to give the user the ability to produce a set of stocks from the 



