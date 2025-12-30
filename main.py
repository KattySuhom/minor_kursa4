import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')
import re
from datetime import datetime
import random
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (Input, Dense, Dropout, Embedding, Flatten, 
                                     Concatenate, BatchNormalization, Add,
                                     Attention, GlobalAveragePooling1D)
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import time

class StudentDataAnalyzer:
    """Класс для анализа данных студентов с оптимизированной нейросетью"""
    
    def __init__(self, file_path='students_data.csv', events_file='plan.xlsx - общий.csv'):
        """Инициализация анализатора"""
        self.file_path = file_path
        self.events_file = events_file
        self.df = None
        self.events_df = None
        self.processed = False
        self.model = None
        self.model_trained = False
        self.training_time = 0
        
        # Инициализация кодировщиков
        self.mlb_interests = MultiLabelBinarizer()
        self.mlb_hobbies = MultiLabelBinarizer()
        self.label_encoder_institute = LabelEncoder()
        self.label_encoder_generation = LabelEncoder()
        self.label_encoder_events = LabelEncoder()
        self.scaler_age = StandardScaler()
        
        # Настройки нейросети
        self.batch_size = 32
        self.epochs = 25  # Уменьшено для быстрой работы
        self.validation_split = 0.2
        self.learning_rate = 0.001
        
    def load_and_preprocess(self):
        """Быстрая загрузка и предобработка данных"""
        print("="*80)
        print("🤖 СИСТЕМА РЕКОМЕНДАЦИЙ МЕРОПРИЯТИЙ С НЕЙРОСЕТЬЮ")
        print("="*80)
        
        print("\n🚀 БЫСТРАЯ ЗАГРУЗКА ДАННЫХ...")
        
        # 1. Быстрая загрузка студентов (берем только часть данных для обучения)
        try:
            self.df = pd.read_csv(self.file_path, encoding='utf-8', nrows=1000)  # Только 1000 студентов для скорости
            print("✓ Данные студентов загружены (первые 1000 строк)")
        except:
            try:
                self.df = pd.read_csv(self.file_path, encoding='cp1251', nrows=1000)
                print("✓ Данные студентов загружены (первые 1000 строк)")
            except:
                print("❌ Ошибка загрузки данных студентов")
                return False
        
        # 2. Быстрая загрузка мероприятий
        try:
            self.events_df = pd.read_csv(self.events_file, encoding='utf-8', nrows=50)  # Только 50 мероприятий
            print("✓ План мероприятий загружен (первые 50 мероприятий)")
        except Exception as e:
            print(f"⚠ Не удалось загрузить план мероприятий: {e}")
            print("  Создаем демо-план...")
            self._create_fast_demo_events()
        
        # 3. Быстрая предобработка
        print("\n⚡ БЫСТРАЯ ПРЕДОБРАБОТКА...")
        start_time = time.time()
        self._fast_preprocess_data()
        preprocessing_time = time.time() - start_time
        print(f"✓ Предобработка завершена за {preprocessing_time:.2f} сек")
        
        # 4. Подготовка данных для нейросети
        print("\n🧮 ПОДГОТОВКА ДАННЫХ ДЛЯ НЕЙРОСЕТИ...")
        self._prepare_neural_network_data()
        
        # 5. Быстрое обучение нейросети
        print("\n" + "="*80)
        print("🧠 ОБУЧЕНИЕ НЕЙРОННОЙ СЕТИ (25 ЭПОХ)")
        print("="*80)
        
        start_time = time.time()
        success = self._train_fast_neural_network()
        self.training_time = time.time() - start_time
        
        if success:
            print(f"\n✅ НЕЙРОСЕТЬ ОБУЧЕНА УСПЕШНО!")
            print(f"   • Время обучения: {self.training_time:.2f} сек")
            print(f"   • Эпох: {self.epochs}")
            print(f"   • Размер батча: {self.batch_size}")
            
            # 6. Быстрая оценка
            self._quick_evaluation()
            
            self.processed = True
            return True
        else:
            print("❌ Ошибка обучения нейросети")
            return False
    
    def _create_fast_demo_events(self):
        """Создание быстрого демо-плана мероприятий"""
        events = [
            "Фестиваль студенческого творчества",
            "Научная конференция 'Молодые исследователи'",
            "Спортивный турнир 'Кубок первокурсника'",
            "Волонтерская акция 'Доброе сердце'",
            "Киберспортивный турнир",
            "Карьерная ярмарка",
            "Концерт ко Дню студента",
            "Хакатон по программированию",
            "Выставка студенческих работ",
            "Танцевальный баттл",
            "Литературный вечер",
            "Квест по кампусу",
            "Мастер-класс по ораторскому искусству",
            "Кинопоказ с обсуждением",
            "Ярмарка проектов"
        ]
        
        self.events_df = pd.DataFrame({
            'Название мероприятия / события': events,
            'Направление воспитательной работы': [
                'Творчество', 'Наука', 'Спорт', 'Волонтерство', 'Технологии',
                'Карьера', 'Творчество', 'Технологии', 'Творчество', 'Спорт',
                'Культура', 'Развлекательное', 'Образование', 'Культура', 'Проекты'
            ],
            'Уровень мероприятия / события': ['Университет'] * 15,
            'Формат мероприятия / события': ['Очный'] * 15
        })
        print(f"  Создано {len(self.events_df)} демо-мероприятий")
    
    def _fast_preprocess_data(self):
        """Быстрая предобработка данных"""
        # Нормализация институтов
        if 'Ваше учебно-структурное подразделение' in self.df.columns:
            self.df['Институт_норм'] = self.df['Ваше учебно-структурное подразделение'].apply(
                lambda x: str(x).split('«')[-1].split('»')[0] if '«' in str(x) else str(x).split('"')[-1].split('"')[0] 
                if '"' in str(x) else str(x)[:30]
            )
        
        # Обработка интересов
        if 'Какая сфера Вам интересна?' in self.df.columns:
            self.df['Интересы_список'] = self.df['Какая сфера Вам интересна?'].apply(
                lambda x: [str(i).strip()[:20] for i in str(x).split(',')[:3]] if pd.notna(x) else []
            )
        
        # Год рождения и поколение
        if 'Ваша дата рождения' in self.df.columns:
            self.df['Год_рождения'] = self.df['Ваша дата рождения'].apply(
                lambda x: int(str(x)[-4:]) if str(x)[-4:].isdigit() else 2000
            )
            current_year = 2025
            self.df['Возраст'] = current_year - self.df['Год_рождения']
            
            # Поколения
            def get_gen(year):
                if year >= 2005: return 'Gen Z'
                elif year >= 1995: return 'Millennials'
                elif year >= 1980: return 'Gen X'
                else: return 'Boomers'
            
            self.df['Поколение'] = self.df['Год_рождения'].apply(get_gen)
        
        # Заполнение пропусков
        self.df = self.df.fillna({
            'Институт_норм': 'Неизвестно',
            'Интересы_список': '[]',
            'Возраст': 20,
            'Поколение': 'Gen Z'
        })
        
        print(f"  Обработано {len(self.df)} студентов")
    
    def _prepare_neural_network_data(self):
        """Подготовка данных для нейросети"""
        print("  Кодирование признаков...")
        
        # 1. Подготовка интересов
        all_interests = []
        for interests in self.df['Интересы_список']:
            if isinstance(interests, list):
                all_interests.extend(interests[:5])  # Берем только первые 5 интересов
        
        # Берем только топ-20 интересов для скорости
        if all_interests:
            top_interests = [item[0] for item in Counter(all_interests).most_common(20)]
            self.mlb_interests.fit([top_interests])
        else:
            self.mlb_interests.fit([['Творчество', 'Спорт', 'Наука', 'Волонтерство']])
        
        # 2. Кодирование институтов
        self.label_encoder_institute.fit(self.df['Институт_норм'].unique())
        
        # 3. Кодирование поколений
        self.label_encoder_generation.fit(self.df['Поколение'].unique())
        
        # 4. Кодирование мероприятий
        self.label_encoder_events.fit(self.events_df['Название мероприятия / события'])
        
        # 5. Нормализация возраста
        if 'Возраст' in self.df.columns:
            self.scaler_age.fit(self.df[['Возраст']])
        
        print(f"  ✓ Признаки подготовлены")
        print(f"    • Интересов: {len(self.mlb_interests.classes_)}")
        print(f"    • Институтов: {len(self.label_encoder_institute.classes_)}")
        print(f"    • Поколений: {len(self.label_encoder_generation.classes_)}")
        print(f"    • Мероприятий: {len(self.label_encoder_events.classes_)}")
    
    def _create_training_samples(self, n_samples=500):
        """Создание тренировочных данных (упрощенное)"""
        print("  Создание тренировочных данных...")
        
        # Берем только часть данных для скорости
        n_samples = min(n_samples, len(self.df))
        
        X_interests = []
        X_institute = []
        X_generation = []
        X_age = []
        y = []
        
        num_events = len(self.label_encoder_events.classes_)
        
        for i in range(n_samples):
            if i >= len(self.df):
                break
                
            row = self.df.iloc[i]
            
            # Интересы
            interests = row.get('Интересы_список', [])
            if not isinstance(interests, list):
                interests = []
            interests_vec = self.mlb_interests.transform([interests[:3]])[0]
            X_interests.append(interests_vec)
            
            # Институт
            institute = row.get('Институт_норм', 'Неизвестно')
            try:
                X_institute.append(self.label_encoder_institute.transform([institute])[0])
            except:
                X_institute.append(0)
            
            # Поколение
            generation = row.get('Поколение', 'Gen Z')
            try:
                X_generation.append(self.label_encoder_generation.transform([generation])[0])
            except:
                X_generation.append(0)
            
            # Возраст
            age = row.get('Возраст', 20)
            X_age.append(float(age))
            
            # Целевая переменная (симуляция предпочтений)
            # Простая эвристика на основе интересов
            event_probs = np.zeros(num_events)
            
            interests_text = ' '.join(interests).lower()
            for j, event_name in enumerate(self.label_encoder_events.classes_):
                event_lower = str(event_name).lower()
                score = 0.1  # Базовый шанс
                
                # Простые правила
                if any(word in interests_text for word in ['творч', 'искусств', 'музык']):
                    if any(word in event_lower for word in ['фестивал', 'концерт', 'выставк']):
                        score += 0.3
                
                if any(word in interests_text for word in ['спорт', 'фитнес', 'трен']):
                    if any(word in event_lower for word in ['спорт', 'турнир', 'соревнован']):
                        score += 0.3
                
                if any(word in interests_text for word in ['наук', 'исслед', 'техн']):
                    if any(word in event_lower for word in ['конференц', 'хакатон', 'научн']):
                        score += 0.3
                
                if any(word in interests_text for word in ['волонтер', 'помощь', 'социаль']):
                    if any(word in event_lower for word in ['волонтер', 'акци', 'помощ']):
                        score += 0.3
                
                event_probs[j] = score
            
            # Нормализация и добавление шума
            event_probs = event_probs / (event_probs.sum() + 1e-10)
            event_probs = event_probs + np.random.normal(0, 0.05, num_events)
            event_probs = np.clip(event_probs, 0, 1)
            event_probs = event_probs / (event_probs.sum() + 1e-10)
            
            y.append(event_probs)
        
        # Нормализация возраста
        if X_age:
            X_age = self.scaler_age.transform(np.array(X_age).reshape(-1, 1)).flatten()
        
        return (np.array(X_interests), np.array(X_institute), 
                np.array(X_generation), np.array(X_age)), np.array(y)
    
    def _build_fast_neural_network(self, input_dim, num_events):
        """Построение быстрой и эффективной нейросети"""
        
        # Входные слои
        interests_input = Input(shape=(input_dim,), name='interests_input')
        institute_input = Input(shape=(1,), name='institute_input')
        generation_input = Input(shape=(1,), name='generation_input')
        age_input = Input(shape=(1,), name='age_input')
        
        # 1. Обработка интересов (главный признак)
        x = Dense(64, activation='relu', kernel_regularizer=l2(0.001))(interests_input)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        
        x = Dense(32, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        
        # 2. Эмбеддинги для категориальных признаков
        institute_emb = Embedding(
            input_dim=len(self.label_encoder_institute.classes_) + 1,
            output_dim=4,
            embeddings_regularizer=l2(0.001)
        )(institute_input)
        institute_emb = Flatten()(institute_emb)
        
        generation_emb = Embedding(
            input_dim=len(self.label_encoder_generation.classes_) + 1,
            output_dim=2,
            embeddings_regularizer=l2(0.001)
        )(generation_input)
        generation_emb = Flatten()(generation_emb)
        
        # 3. Объединение всех признаков
        concatenated = Concatenate()([x, institute_emb, generation_emb, age_input])
        
        # 4. Общие слои
        x = Dense(48, activation='relu', kernel_regularizer=l2(0.001))(concatenated)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)
        
        x = Dense(24, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)
        
        # 5. Выходной слой
        output = Dense(num_events, activation='softmax', name='predictions')(x)
        
        # Создание модели
        model = Model(
            inputs=[interests_input, institute_input, generation_input, age_input],
            outputs=output
        )
        
        # Компиляция с оптимизированными параметрами
        optimizer = Adam(learning_rate=self.learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
        )
        
        return model
    
    def _train_fast_neural_network(self):
        """Быстрое обучение нейросети"""
        try:
            # 1. Создание данных
            print("  Создание тренировочных данных...")
            X, y = self._create_training_samples(n_samples=800)  # 800 примеров
            X_interests, X_institute, X_generation, X_age = X
            
            print(f"  ✓ Создано {len(X_interests)} примеров")
            
            # 2. Разделение на train/validation
            print("  Разделение данных...")
            (X_i_train, X_i_val, 
             X_inst_train, X_inst_val,
             X_gen_train, X_gen_val,
             X_age_train, X_age_val,
             y_train, y_val) = train_test_split(
                X_interests, X_institute, X_generation, X_age, y,
                test_size=self.validation_split,
                random_state=42,
                stratify=np.argmax(y, axis=1)  # Стратификация по основному мероприятию
            )
            
            print(f"  • Обучающая выборка: {len(X_i_train)}")
            print(f"  • Валидационная выборка: {len(X_i_val)}")
            
            # 3. Построение модели
            print("  Построение архитектуры нейросети...")
            input_dim = X_interests.shape[1]
            num_events = y.shape[1]
            
            self.model = self._build_fast_neural_network(input_dim, num_events)
            
            print(f"  ✓ Архитектура построена")
            print(f"    • Параметры: {self.model.count_params():,}")
            print(f"    • Слоев: {len(self.model.layers)}")
            
            # 4. Коллбэки для быстрого обучения
            callbacks = [
                EarlyStopping(
                    monitor='val_loss',
                    patience=5,
                    restore_best_weights=True,
                    verbose=1
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=3,
                    min_lr=1e-6,
                    verbose=1
                ),
                ModelCheckpoint(
                    'fast_recommendation_model.h5',
                    monitor='val_top_3_accuracy',
                    save_best_only=True,
                    verbose=1
                )
            ]
            
            # 5. Обучение
            print("\n  🚀 НАЧАЛО ОБУЧЕНИЯ НЕЙРОСЕТИ")
            print("  " + "="*50)
            
            history = self.model.fit(
                [X_i_train, X_inst_train, X_gen_train, X_age_train],
                y_train,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_data=(
                    [X_i_val, X_inst_val, X_gen_val, X_age_val],
                    y_val
                ),
                callbacks=callbacks,
                verbose=1
            )
            
            # 6. Сохранение истории обучения
            self.training_history = history.history
            
            self.model_trained = True
            return True
            
        except Exception as e:
            print(f"  ❌ Ошибка обучения: {str(e)}")
            return False
    
    def _quick_evaluation(self):
        """Быстрая оценка модели"""
        print("\n  📊 БЫСТРАЯ ОЦЕНКА МОДЕЛИ")
        print("  " + "-"*40)
        
        if hasattr(self, 'training_history'):
            # Последние значения метрик
            train_acc = self.training_history['accuracy'][-1]
            val_acc = self.training_history['val_accuracy'][-1]
            train_top3 = self.training_history['top_3_accuracy'][-1]
            val_top3 = self.training_history['val_top_3_accuracy'][-1]
            
            print(f"  • Точность на обучении: {train_acc:.3f}")
            print(f"  • Точность на валидации: {val_acc:.3f}")
            print(f"  • Top-3 точность (обучение): {train_top3:.3f}")
            print(f"  • Top-3 точность (валидация): {val_top3:.3f}")
            
            # Визуализация обучения
            self._plot_fast_training_history()
        
        # Тест на нескольких примерах
        print("\n  🧪 ТЕСТ НА 5 СЛУЧАЙНЫХ СТУДЕНТАХ:")
        self._test_random_predictions(n=5)
    
    def _plot_fast_training_history(self):
        """Быстрая визуализация обучения"""
        if not hasattr(self, 'training_history'):
            return
            
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Потери
        axes[0].plot(self.training_history['loss'], label='Training Loss', linewidth=2)
        axes[0].plot(self.training_history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_title('Потери при обучении', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Эпоха')
        axes[0].set_ylabel('Потери')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Точность
        axes[1].plot(self.training_history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[1].plot(self.training_history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[1].set_title('Точность при обучении', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Эпоха')
        axes[1].set_ylabel('Точность')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def _test_random_predictions(self, n=5):
        """Тест предсказаний на случайных студентах"""
        for i in range(min(n, len(self.df))):
            idx = np.random.randint(0, len(self.df))
            student = self.df.iloc[idx]
            
            print(f"\n  👤 Студент {i+1}:")
            print(f"    • Институт: {student.get('Институт_норм', 'Неизвестно')}")
            print(f"    • Поколение: {student.get('Поколение', 'Gen Z')}")
            print(f"    • Интересы: {', '.join(student.get('Интересы_список', []))[:50]}")
            
            # Получение рекомендаций
            recommendations = self.get_event_recommendations_for_student(student, top_n=3)
            
            if recommendations:
                print(f"    🎯 Рекомендации нейросети:")
                for j, rec in enumerate(recommendations[:3], 1):
                    print(f"      {j}. {rec['event']} ({rec['probability']:.2%})")
            else:
                print(f"    ⚠ Нет рекомендаций")
    
    def get_event_recommendations_for_student(self, student_data, top_n=5):
        """Получение рекомендаций для конкретного студента"""
        if not self.model_trained:
            return []
        
        # Подготовка данных студента
        interests = student_data.get('Интересы_список', [])
        if not isinstance(interests, list):
            interests = []
        
        institute = student_data.get('Институт_норм', 'Неизвестно')
        generation = student_data.get('Поколение', 'Gen Z')
        age = student_data.get('Возраст', 20)
        
        # Кодирование
        try:
            interests_vec = self.mlb_interests.transform([interests[:3]])[0]
        except:
            interests_vec = np.zeros(len(self.mlb_interests.classes_))
        
        try:
            institute_encoded = self.label_encoder_institute.transform([institute])[0]
        except:
            institute_encoded = 0
        
        try:
            generation_encoded = self.label_encoder_generation.transform([generation])[0]
        except:
            generation_encoded = 0
        
        # Нормализация возраста
        age_scaled = self.scaler_age.transform([[age]])[0][0]
        
        # Предсказание
        predictions = self.model.predict(
            [np.array([interests_vec]), 
             np.array([institute_encoded]),
             np.array([generation_encoded]),
             np.array([age_scaled])],
            verbose=0
        )[0]
        
        # Топ-N рекомендаций
        top_indices = np.argsort(predictions)[::-1][:top_n]
        recommendations = []
        
        for idx in top_indices:
            try:
                event_name = self.label_encoder_events.inverse_transform([idx])[0]
            except:
                event_name = f"Мероприятие {idx}"
            
            probability = predictions[idx]
            
            # Информация о мероприятии
            event_info = None
            if self.events_df is not None:
                matching = self.events_df[
                    self.events_df['Название мероприятия / события'] == event_name
                ]
                if not matching.empty:
                    event_info = matching.iloc[0].to_dict()
            
            recommendations.append({
                'event': event_name,
                'probability': float(probability),
                'info': event_info
            })
        
        return recommendations
    
    # ==================== ОСНОВНОЙ ИНТЕРФЕЙС ====================
    
    def show_menu(self):
        """Показать главное меню"""
        print("\n" + "="*80)
        print("🎯 ГЛАВНОЕ МЕНЮ - РЕКОМЕНДАЦИИ МЕРОПРИЯТИЙ")
        print("="*80)
        
        if self.model_trained:
            print(f"🤖 Нейросеть обучена ({self.training_time:.1f} сек, {self.epochs} эпох)")
        
        print("\n👥 ВЫБЕРИТЕ РЕЖИМ:")
        print("  1. 🎓 Персональные рекомендации (нейросеть)")
        print("  2. 👨‍💼 Поиск студентов по интересам")
        print("  3. 📊 Анализ поколений")
        print("  4. 🏫 Рекомендации для института")
        print("  5. 📈 Статистика данных")
        print("  6. 🤖 Информация о нейросети")
        print("  0. ❌ Выход")
        
        while True:
            try:
                choice = int(input("\nВыберите режим (0-6): "))
                if 0 <= choice <= 6:
                    return choice
                else:
                    print("❌ Пожалуйста, введите число от 0 до 6")
            except ValueError:
                print("❌ Пожалуйста, введите корректное число")
    
    def personal_recommendations(self):
        """Персональные рекомендации от нейросети"""
        print("\n" + "="*80)
        print("🎓 ПЕРСОНАЛЬНЫЕ РЕКОМЕНДАЦИИ МЕРОПРИЯТИЙ")
        print("="*80)
        
        if not self.model_trained:
            print("❌ Нейросеть не обучена")
            return
        
        print("\n📝 ВВЕДИТЕ ВАШИ ДАННЫЕ:")
        
        # Простой ввод данных
        interests = input("Ваши интересы (через запятую): ").strip()
        if not interests:
            interests = "творчество, спорт, наука"
        
        interests_list = [i.strip() for i in interests.split(',')]
        
        institute = input("Ваш институт (нажмите Enter для пропуска): ").strip()
        if not institute:
            institute = "Институт экономики и менеджмента"
        
        generation = input("Ваше поколение (Gen Z, Millennials, Gen X, Boomers): ").strip()
        if not generation:
            generation = "Gen Z"
        
        age = input("Ваш возраст (нажмите Enter для 20): ").strip()
        if not age:
            age = 20
        else:
            try:
                age = int(age)
            except:
                age = 20
        
        print(f"\n🤖 НЕЙРОСЕТЬ АНАЛИЗИРУЕТ ВАШИ ДАННЫЕ...")
        
        # Создаем данные студента
        student_data = {
            'Интересы_список': interests_list,
            'Институт_норм': institute,
            'Поколение': generation,
            'Возраст': age
        }
        
        # Получаем рекомендации
        recommendations = self.get_event_recommendations_for_student(student_data, top_n=8)
        
        if not recommendations:
            print("❌ Не удалось получить рекомендации")
            return
        
        print(f"\n🎯 ТОП-{len(recommendations)} РЕКОМЕНДАЦИЙ ДЛЯ ВАС:")
        print("="*70)
        
        for i, rec in enumerate(recommendations, 1):
            print(f"\n{i}. {rec['event']}")
            print(f"   🔮 Уверенность: {rec['probability']:.1%}")
            
            if rec['info'] and 'Направление воспитательной работы' in rec['info']:
                print(f"   🎯 Направление: {rec['info']['Направление воспитательной работы']}")
            
            print("-" * 70)
        
        # Анализ рекомендаций
        print(f"\n📈 АНАЛИЗ ВАШИХ РЕКОМЕНДАЦИЙ:")
        
        directions = []
        for rec in recommendations:
            if rec['info'] and 'Направление воспитательной работы' in rec['info']:
                directions.append(rec['info']['Направление воспитательной работы'])
        
        if directions:
            dir_counts = Counter(directions)
            print("  Наиболее частые направления:")
            for direction, count in dir_counts.most_common(3):
                print(f"    • {direction}: {count} мероприятий")
    
    def search_students_by_interests(self):
        """Поиск студентов по интересам (старая функция)"""
        print("\n" + "="*80)
        print("🔍 ПОИСК СТУДЕНТОВ ПО ИНТЕРЕСАМ")
        print("="*80)
        
        if not self.processed:
            print("❌ Данные не загружены")
            return
        
        # Выбор института
        if 'Институт_норм' not in self.df.columns:
            print("❌ Нет данных об институтах")
            return
        
        institutes = sorted(self.df['Институт_норм'].unique())[:10]  # Только первые 10
        print(f"\nДоступные институты:")
        for i, inst in enumerate(institutes, 1):
            print(f"  {i}. {inst}")
        
        try:
            inst_choice = int(input("\nВыберите институт (номер): "))
            if 1 <= inst_choice <= len(institutes):
                selected_institute = institutes[inst_choice-1]
            else:
                print("❌ Неверный выбор")
                return
        except:
            print("❌ Ошибка ввода")
            return
        
        # Поиск
        search_term = input("Введите интерес для поиска: ").strip().lower()
        if not search_term:
            search_term = "творчество"
        
        institute_df = self.df[self.df['Институт_норм'] == selected_institute]
        
        matching = []
        for idx, student in institute_df.iterrows():
            interests = student.get('Интересы_список', [])
            if any(search_term in str(i).lower() for i in interests):
                matching.append(student)
        
        print(f"\n🎯 РЕЗУЛЬТАТЫ ПОИСКА:")
        print(f"  Институт: {selected_institute}")
        print(f"  Поисковый запрос: '{search_term}'")
        print(f"  Найдено: {len(matching)} студентов")
        
        if matching:
            print(f"\n📋 НАЙДЕННЫЕ СТУДЕНТЫ (первые 10):")
            for i, student in enumerate(matching[:10], 1):
                print(f"\n{i}. {student.get('Ваше ФИО', 'Не указано')}")
                interests = student.get('Интересы_список', [])
                if interests:
                    print(f"   • Интересы: {', '.join(interests[:3])}")
    
    def analyze_generations(self):
        """Быстрый анализ поколений"""
        print("\n" + "="*80)
        print("👶 АНАЛИЗ ПОКОЛЕНИЙ ПО ИНТЕРЕСАМ")
        print("="*80)
        
        if 'Поколение' not in self.df.columns:
            print("❌ Нет данных о поколениях")
            return
        
        # Статистика по поколениям
        gen_counts = self.df['Поколение'].value_counts()
        
        print(f"\n📊 РАСПРЕДЕЛЕНИЕ ПО ПОКОЛЕНИЯМ:")
        for generation, count in gen_counts.items():
            percentage = count / len(self.df) * 100
            print(f"  • {generation}: {count} студентов ({percentage:.1f}%)")
        
        # Популярные интересы по поколениям
        print(f"\n🎯 ПОПУЛЯРНЫЕ ИНТЕРЕСЫ ПО ПОКОЛЕНИЯМ:")
        
        for generation in gen_counts.index[:3]:  # Только топ-3 поколения
            gen_df = self.df[self.df['Поколение'] == generation]
            
            interests = []
            for int_list in gen_df['Интересы_список']:
                if isinstance(int_list, list):
                    interests.extend(int_list)
            
            if interests:
                top_interests = Counter(interests).most_common(5)
                print(f"\n  {generation}:")
                for interest, count in top_interests:
                    percentage = count / len(gen_df) * 100
                    print(f"    • {interest}: {count} ({percentage:.1f}%)")
    
    def institute_recommendations(self):
        """Рекомендации для института"""
        print("\n" + "="*80)
        print("🏫 РЕКОМЕНДАЦИИ МЕРОПРИЯТИЙ ДЛЯ ИНСТИТУТА")
        print("="*80)
        
        if not self.model_trained:
            print("❌ Нейросеть не обучена")
            return
        
        # Выбор института
        institutes = sorted(self.df['Институт_норм'].unique())[:8]
        print(f"\nДоступные институты:")
        for i, inst in enumerate(institutes, 1):
            print(f"  {i}. {inst}")
        
        try:
            choice = int(input("\nВыберите институт (номер): "))
            if 1 <= choice <= len(institutes):
                selected_institute = institutes[choice-1]
            else:
                print("❌ Неверный выбор")
                return
        except:
            print("❌ Ошибка ввода")
            return
        
        # Анализ интересов в институте
        institute_df = self.df[self.df['Институт_норм'] == selected_institute]
        
        # Собираем все интересы института
        all_interests = []
        for interests in institute_df['Интересы_список']:
            if isinstance(interests, list):
                all_interests.extend(interests)
        
        if not all_interests:
            print("❌ Нет данных об интересах в этом институте")
            return
        
        # Топ-5 интересов
        top_interests = [item[0] for item in Counter(all_interests).most_common(5)]
        
        print(f"\n🎯 ПОПУЛЯРНЫЕ ИНТЕРЕСЫ В {selected_institute}:")
        for i, interest in enumerate(top_interests, 1):
            count = sum(1 for int_list in institute_df['Интересы_список'] 
                       if isinstance(int_list, list) and interest in int_list)
            percentage = count / len(institute_df) * 100
            print(f"  {i}. {interest} ({percentage:.1f}%)")
        
        # Рекомендации на основе топ-интересов
        print(f"\n🤖 РЕКОМЕНДАЦИИ НЕЙРОСЕТИ ДЛЯ ИНСТИТУТА:")
        
        student_data = {
            'Интересы_список': top_interests[:3],
            'Институт_норм': selected_institute,
            'Поколение': 'Gen Z',  # Самый частый
            'Возраст': 20
        }
        
        recommendations = self.get_event_recommendations_for_student(student_data, top_n=5)
        
        if recommendations:
            for i, rec in enumerate(recommendations, 1):
                print(f"{i}. {rec['event']}")
                if rec['info'] and 'Направление воспитательной работы' in rec['info']:
                    print(f"   🎯 {rec['info']['Направление воспитательной работы']}")
                print()
    
    def show_statistics(self):
        """Показать статистику данных"""
        print("\n" + "="*80)
        print("📊 СТАТИСТИКА ДАННЫХ")
        print("="*80)
        
        if not self.processed:
            print("❌ Данные не загружены")
            return
        
        print(f"\n👥 СТУДЕНТЫ:")
        print(f"  • Всего студентов: {len(self.df)}")
        
        if 'Институт_норм' in self.df.columns:
            institutes = self.df['Институт_норм'].nunique()
            print(f"  • Количество институтов: {institutes}")
        
        if 'Поколение' in self.df.columns:
            generations = self.df['Поколение'].nunique()
            print(f"  • Количество поколений: {generations}")
        
        print(f"\n📅 МЕРОПРИЯТИЯ:")
        print(f"  • Всего мероприятий в плане: {len(self.events_df)}")
        
        if 'Направление воспитательной работы' in self.events_df.columns:
            directions = self.events_df['Направление воспитательной работы'].nunique()
            print(f"  • Количество направлений: {directions}")
        
        print(f"\n🧠 НЕЙРОСЕТЬ:")
        if self.model_trained:
            print(f"  • Статус: Обучена ✓")
            print(f"  • Время обучения: {self.training_time:.1f} сек")
            print(f"  • Эпох обучения: {self.epochs}")
            print(f"  • Параметров: {self.model.count_params():,}")
        else:
            print(f"  • Статус: Не обучена")
    
    def show_neural_network_info(self):
        """Показать информацию о нейросети"""
        print("\n" + "="*80)
        print("🤖 ИНФОРМАЦИЯ О НЕЙРОННОЙ СЕТИ")
        print("="*80)
        
        if not self.model_trained:
            print("❌ Нейросеть не обучена")
            return
        
        print(f"\n🏗️  АРХИТЕКТУРА:")
        print(f"  • Тип: Многослойный перцептрон (MLP)")
        print(f"  • Слоев: {len(self.model.layers)}")
        print(f"  • Параметров: {self.model.count_params():,}")
        
        print(f"\n📊 ВХОДНЫЕ ДАННЫЕ:")
        print(f"  • Признаки интересов: {len(self.mlb_interests.classes_)}")
        print(f"  • Институты: {len(self.label_encoder_institute.classes_)}")
        print(f"  • Поколения: {len(self.label_encoder_generation.classes_)}")
        print(f"  • Мероприятия для рекомендаций: {len(self.label_encoder_events.classes_)}")
        
        print(f"\n⚙️  НАСТРОЙКИ ОБУЧЕНИЯ:")
        print(f"  • Эпох: {self.epochs}")
        print(f"  • Размер батча: {self.batch_size}")
        print(f"  • Learning rate: {self.learning_rate}")
        print(f"  • Время обучения: {self.training_time:.1f} сек")
        
        print(f"\n📈 МЕТРИКИ (последняя эпоха):")
        if hasattr(self, 'training_history'):
            for metric in ['accuracy', 'val_accuracy', 'top_3_accuracy', 'val_top_3_accuracy']:
                if metric in self.training_history and self.training_history[metric]:
                    last_value = self.training_history[metric][-1]
                    print(f"  • {metric}: {last_value:.3f}")
        
        print(f"\n💡 КАК ЭТО РАБОТАЕТ:")
        print("  1. Нейросеть анализирует интересы студента")
        print("  2. Учитывает институт и поколение")
        print("  3. На основе обученных паттернов предсказывает интересы к мероприятиям")
        print("  4. Выдает топ-N рекомендаций с вероятностями")

# ==================== ОСНОВНАЯ ПРОГРАММА ====================

def main():
    """Основная функция программы"""
    print("="*80)
    print("🎯 СИСТЕМА РЕКОМЕНДАЦИЙ МЕРОПРИЯТИЙ РГУ им. А.Н. Косыгина")
    print("               с нейросетью на TensorFlow/Keras")
    print("="*80)
    
    print("\n🚀 Инициализация системы...")
    
    # Создаем анализатор
    analyzer = StudentDataAnalyzer()
    
    # Быстрая загрузка и обучение
    print("\n" + "="*80)
    print("⚡ БЫСТРАЯ ЗАГРУЗКА И ОБУЧЕНИЕ")
    print("="*80)
    
    if not analyzer.load_and_preprocess():
        print("\n❌ Не удалось инициализировать систему")
        return
    
    # Основной цикл
    while True:
        choice = analyzer.show_menu()
        
        if choice == 0:
            print("\n👋 Спасибо за использование системы! До свидания!")
            break
        elif choice == 1:
            analyzer.personal_recommendations()
        elif choice == 2:
            analyzer.search_students_by_interests()
        elif choice == 3:
            analyzer.analyze_generations()
        elif choice == 4:
            analyzer.institute_recommendations()
        elif choice == 5:
            analyzer.show_statistics()
        elif choice == 6:
            analyzer.show_neural_network_info()
        
        if choice != 0:
            input("\n↵ Нажмите Enter для продолжения...")

if __name__ == "__main__":
    # Проверка версии TensorFlow
    print(f"TensorFlow версия: {tf.__version__}")
    print(f"Keras версия: {tf.keras.__version__}")
    
    # Запуск программы
    main()
