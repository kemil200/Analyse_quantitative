# -*- coding: utf-8 -*-
"""
Projet CAPM en Python
Calcul du bêta, alpha et rendement attendu selon le modèle CAPM
"""

import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

# =============================================================================
# Paramètres
# =============================================================================
START_DATE = "2020-01-01"
END_DATE = "2023-12-31"
ASSET = "AAPL"
MARKET = "^GSPC"
RISK_FREE = "^TNX"  # Taux à 10 ans (Treasury Yield)

# =============================================================================
# Téléchargement des données
# =============================================================================
print("Téléchargement des données...")
try:
    data = yf.download([ASSET, MARKET, RISK_FREE], start=START_DATE, end=END_DATE)
    
    # Gestion des colonnes MultiIndex de yfinance (nouvelle API)
    if isinstance(data.columns, pd.MultiIndex):
        # Nouvelle structure: niveau 0 = Price, niveau 1 = Ticker
        # Utiliser 'Close' pour les prix ajustés (yfinance gère déjà l'ajustement)
        if ('Close', ASSET) in data.columns:
            prices = data.xs('Close', axis=1, level=0)
        elif ('Adj Close', ASSET) in data.columns:
            prices = data.xs('Adj Close', axis=1, level=0)
        else:
            # Fallback: prendre la première colonne pour chaque ticker
            prices = pd.DataFrame()
            for ticker in [ASSET, MARKET, RISK_FREE]:
                ticker_cols = [col for col in data.columns if col[1] == ticker]
                if ticker_cols:
                    prices[ticker] = data[ticker_cols[0]]
    else:
        # Ancienne structure (yfinance < 0.2)
        if 'Adj Close' in data.columns:
            prices = data['Adj Close']
        elif 'Close' in data.columns:
            prices = data['Close']
        else:
            prices = data
    
    # Renommage des colonnes
    prices.columns = [ASSET, MARKET, RISK_FREE]
    prices.dropna(inplace=True)
    
    if prices.empty:
        raise ValueError("Aucune donnée disponible après nettoyage.")
    
    print(f"Données téléchargées: {len(prices)} observations")
    
except Exception as e:
    print(f"Erreur lors du téléchargement: {e}")
    raise

# =============================================================================
# Calcul des rendements
# =============================================================================
returns = prices.pct_change().dropna()
asset_ret = returns[ASSET]
market_ret = returns[MARKET]

# Taux sans risque: ^TNX est déjà en %, division par 100 pour obtenir décimal
# Conversion annualisée -> journalière (252 jours de trading)
rf_daily = returns[RISK_FREE] / 100 / 252

# =============================================================================
# Régression OLS pour le CAPM
# =============================================================================
X = market_ret.values
Y = asset_ret.values
X_const = sm.add_constant(X)

model = sm.OLS(Y, X_const).fit()
beta = model.params[1]
alpha = model.params[0]

# =============================================================================
# Statistiques du modèle
# =============================================================================
print("\n" + "="*60)
print("RÉGRESSION CAPM")
print("="*60)
print(model.summary())

# =============================================================================
# Calcul du rendement attendu selon CAPM
# =============================================================================
annual_market_return = market_ret.mean() * 252
annual_rf = rf_daily.mean() * 252
market_premium = annual_market_return - annual_rf
expected_return = annual_rf + beta * market_premium

# Rendement réel de l'actif pour comparaison
actual_annual_return = asset_ret.mean() * 252

# =============================================================================
# Affichage des résultats
# =============================================================================
print("\n" + "="*60)
print("RESULTATS CAPM")
print("="*60)
print(f"Beta                   : {beta:.4f}")
print(f"Alpha                  : {alpha:.6f} (p-value: {model.pvalues[0]:.4f})")
print(f"R2 ajuste              : {model.rsquared_adj:.4f}")
print(f"\nRendement annuel moyen du marche : {annual_market_return:.2%}")
print(f"Taux sans risque annuel moyen  : {annual_rf:.2%}")
print(f"Prime de risque du marche      : {market_premium:.2%}")
print(f"\nRendement attendu de {ASSET} selon CAPM : {expected_return:.2%}")
print(f"Rendement reel de {ASSET}               : {actual_annual_return:.2%}")
print(f"Surperformance (Jensen)       : {(actual_annual_return - expected_return):.2%}")

# =============================================================================
# Graphique - Droite caractéristique
# =============================================================================
plt.figure(figsize=(10, 6))
plt.scatter(market_ret, asset_ret, alpha=0.5, s=10, label='Données')
plt.plot(market_ret, model.predict(X_const), color='red', linewidth=2, 
         label=f'Droite de régression (β = {beta:.4f})')

# Ajout de l'équation et R² sur le graphique
equation = f'y = {alpha:.6f} + {beta:.4f}x\nR² = {model.rsquared:.4f}'
plt.text(0.02, 0.98, equation, transform=plt.gca().transAxes, 
         fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.xlabel("Rendements du marché")
plt.ylabel(f"Rendements de {ASSET}")
plt.title(f"Droite caractéristique : {ASSET} vs {MARKET}")
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"capm_{ASSET}.png", dpi=150)
print(f"\nGraphique sauvegardé: capm_{ASSET}.png")
plt.show()
