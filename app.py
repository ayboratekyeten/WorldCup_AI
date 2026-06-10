import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt
from src.predictor import predict_match
from src.scraper import get_live_elo
import config

st.set_page_config(page_title="WorldCup AI Predictor", page_icon="🏆", layout="centered")

st.title("⚽ WorldCup AI: Quant Tahmin Motoru")
st.markdown("Makine öğrenmesi ve kantitatif geçmiş veriler kullanılarak eğitilmiş **1X2 Maç Sonucu Tahmin Sistemi**.")
st.divider()

@st.cache_data
def get_teams():
    try:
        df = pd.read_csv(config.CLEAN_DATA)
        return sorted(list(set(df['home_team'].unique()) | set(df['away_team'].unique())))
    except:
        return ["Turkey", "Portugal", "Argentina", "France", "Germany", "Brazil"]

team_list = get_teams()
col1, col2 = st.columns(2)

with col1:
    home_team = st.selectbox("🏠 Ev Sahibi Takım", team_list, index=team_list.index("Turkey") if "Turkey" in team_list else 0)
with col2:
    away_team = st.selectbox("✈️ Deplasman Takımı", team_list, index=team_list.index("Portugal") if "Portugal" in team_list else 1)

with st.expander("⚙️ Gelişmiş Maç Ayarları"):
    is_neutral = st.checkbox("Tarafsız Saha (Dünya Kupası/Avrupa Şampiyonası)", value=True)
    neutral_val = 1 if is_neutral else 0
    tournament_weight = st.slider("Turnuva Zorluk Ağırlığı", min_value=0.5, max_value=3.0, value=3.0, step=0.5)

if st.button("🔮 Yapay Zeka Tahminini Getir", use_container_width=True):
    if home_team == away_team:
        st.error("Aynı takımı seçemezsiniz! Lütfen farklı bir rakip seçin.")
    else:
        with st.spinner('🌐 Canlı güç verileri çekiliyor ve kuantitatif analiz yapılıyor...'):
            
            live_h_elo = get_live_elo(home_team)
            live_a_elo = get_live_elo(away_team)
            
            # Artık 3 değişken dönüyor (Olasılıklar, Veri Matrisi, Model)
            # Canlı ELO'ları ve SHAP anahtarını fonksiyona gönderiyoruz
            result_data = predict_match(home_team, away_team, is_neutral=neutral_val, tournament_weight=tournament_weight, live_h_elo=live_h_elo, live_a_elo=live_a_elo, return_shap=True)
            
            if result_data:
                prob_dict, features_df, model = result_data
                st.success("✅ Çoklu Tahmin Başarıyla Tamamlandı!")
                
                st.info(f"📊 **Güncel Güç Endeksi (ELO):** {home_team} ({live_h_elo:.0f}) ⚔️ {away_team} ({live_a_elo:.0f})")
                
                # --- SÖZLÜKLERİ PARÇALA ---
                mr = prob_dict['match_result']
                o25 = prob_dict['over_25']
                btts = prob_dict['btts']
                
                st.markdown("---")
                st.markdown(f"## 🎫 YZ İddaa Kuponu: {home_team} vs {away_team}")
                
                # 3 Kolonlu Şık Tasarım
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown("#### 🏆 Taraf Bahsi")
                    st.progress(int(mr.get(1, 0)*100), text=f"{home_team}: %{mr.get(1, 0)*100:.1f}")
                    st.progress(int(mr.get(0, 0)*100), text=f"Beraberlik: %{mr.get(0, 0)*100:.1f}")
                    st.progress(int(mr.get(2, 0)*100), text=f"{away_team}: %{mr.get(2, 0)*100:.1f}")
                
                with col2:
                    st.markdown("#### ⚽ 2.5 Alt/Üst")
                    st.metric(label="2.5 ÜST Olasılığı", value=f"%{o25.get(1, 0)*100:.1f}")
                    st.metric(label="2.5 ALT Olasılığı", value=f"%{o25.get(0, 0)*100:.1f}")
                
                with col3:
                    st.markdown("#### 🤝 KG Var/Yok")
                    st.metric(label="KG VAR (BTTS)", value=f"%{btts.get(1, 0)*100:.1f}")
                    st.metric(label="KG YOK", value=f"%{btts.get(0, 0)*100:.1f}")
                
                
                # --- SHAP KARAR ANALİZİ ---
                st.markdown("---")
                st.markdown("### 🧠 Kuantitatif Karar Analizi")
                st.markdown(f"Aşağıdaki grafik, modelin **{home_team} Galibiyeti** kararına hangi faktörlerin pozitif (yeşil) veya negatif (kırmızı) yönde marjinal etki ettiğini gösterir.")
                
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(features_df)
                
                # Sınıf 1 (Ev sahibi galibiyeti) için etki analizi
                home_win_shap = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0, :, 1]
                
                shap_df = pd.DataFrame({
                    'Özellik': features_df.columns,
                    'Marjinal Etki': home_win_shap
                }).sort_values(by='Marjinal Etki', ascending=True)

                fig, ax = plt.subplots(figsize=(10, 6))
                colors = ['#ff4b4b' if x < 0 else '#00cc96' for x in shap_df['Marjinal Etki']]
                
                ax.barh(shap_df['Özellik'], shap_df['Marjinal Etki'], color=colors)
                ax.set_xlabel("Kazanma Olasılığına Marjinal Etki (Ceteris Paribus)")
                ax.set_title("Özelliklerin Karara Etkisi", pad=20)
                ax.grid(axis='x', linestyle='--', alpha=0.7)
                
                st.pyplot(fig)