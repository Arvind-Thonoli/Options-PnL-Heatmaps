# Options Pricing and P&L Heatmap Explorer

An interactive Streamlit application for exploring how option prices and hypothetical position P&L vary across underlying-asset prices and implied-volatility assumptions.

## Overview

The app builds grids over user-selected stock-price and volatility ranges and displays heatmaps for:
- Call option prices
- Put option prices
- Call position P&L based on a user-entered purchase price
- Put position P&L based on a user-entered purchase price

Inputs are provided through the Streamlit sidebar, including strike price, time to maturity, risk-free rate, volatility range, underlying-price range and option entry prices.

## Technology

- Python
- Streamlit
- NumPy
- SciPy
- Matplotlib

## Run locally

1. Clone this repository.
2. Install the listed dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the application:
   ```bash
   streamlit run Pricing.py
   ```

## Notes

The displayed P&L is calculated as the modelled option value less the user-entered option purchase price. It is a scenario-analysis tool, not a trading system or investment recommendation. Validate the pricing implementation and assumptions independently before relying on numerical outputs.

## Repository structure

- `Pricing.py`: Streamlit application and heatmap calculations.
- `requirements.txt`: Python dependencies.
## Application Screenshots

### Options Pricing Heatmaps
![Options pricing heatmaps](images/options-heatmap.png)

### Profit and Loss Heatmaps
![Options PnL heatmaps](images/pnl-heatmap.png)
