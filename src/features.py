"""Feature engineering compartilhada entre treinamento e inferência."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona a feature obrigatória de comprometimento de renda.

    A divisão é protegida contra renda nula/ausente para que a mesma regra
    possa ser usada com segurança no treinamento e no endpoint /predict.
    """
    result = df.copy()
    income = pd.to_numeric(result["person_income"], errors="coerce")
    loan_amount = pd.to_numeric(result["loan_amnt"], errors="coerce")
    result["comprometimento_renda"] = np.where(
        income.gt(0), (loan_amount / income) * 100.0, np.nan
    )
    return result


def clean_invalid_domain_values(df: pd.DataFrame) -> pd.DataFrame:
    """Converte valores fora de domínio em NaN para imputação posterior.

    A base contém idades e tempos de emprego incompatíveis com o domínio
    observado. Não removemos linhas: preservamos a amostra e deixamos o
    imputador treinado resolver os valores ausentes sem data leakage.
    """
    result = df.copy()
    result.loc[result["person_age"] > 100, "person_age"] = np.nan
    result.loc[result["person_emp_length"] > 60, "person_emp_length"] = np.nan
    result.loc[result["person_income"] <= 0, "person_income"] = np.nan
    return result
