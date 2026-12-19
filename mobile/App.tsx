import 'react-native-gesture-handler';

import { createBottomTabNavigator } from '@react-navigation/bottom-tabs';
import { NavigationContainer } from '@react-navigation/native';
import { createStackNavigator, TransitionPresets } from '@react-navigation/stack';
import { StatusBar } from 'expo-status-bar';
import { Gauge, Map as MapIcon, Trophy, type LucideIcon } from 'lucide-react-native';
import { useState } from 'react';
import { StyleSheet } from 'react-native';
import { GestureHandlerRootView } from 'react-native-gesture-handler';
import { SafeAreaProvider } from 'react-native-safe-area-context';

import { SplashScreenOverlay } from './src/components/SplashScreenOverlay';
import { AppProvider } from './src/context/AppContext';
import type { MainTabParamList, RootStackParamList } from './src/navigation/types';
import { BenchmarkScreen } from './src/screens/BenchmarkScreen';
import { ExplanationScreen } from './src/screens/ExplanationScreen';
import { HomeScreen } from './src/screens/HomeScreen';
import { PredictionScreen } from './src/screens/PredictionScreen';
import { ProfileScreen } from './src/screens/ProfileScreen';
import { colors, navigationTheme, tabBarStyle } from './src/theme';

const Stack = createStackNavigator<RootStackParamList>();
const Tab = createBottomTabNavigator<MainTabParamList>();

const TAB_ICONS: Record<keyof MainTabParamList, LucideIcon> = {
  Home: MapIcon,
  Prediction: Gauge,
  Benchmark: Trophy,
};

function MainTabs() {
  return (
    <Tab.Navigator
      screenOptions={({ route }) => ({
        headerShown: false,
        tabBarActiveTintColor: colors.primary,
        tabBarInactiveTintColor: colors.textSecondary,
        tabBarStyle,
        tabBarLabelStyle: styles.tabLabel,
        tabBarIcon: ({ color, size }) => {
          const Icon = TAB_ICONS[route.name];
          return <Icon color={color} size={size - 2} />;
        },
      })}
    >
      <Tab.Screen name="Home" component={HomeScreen} options={{ title: 'Harita' }} />
      <Tab.Screen name="Prediction" component={PredictionScreen} options={{ title: 'Tahmin' }} />
      <Tab.Screen name="Benchmark" component={BenchmarkScreen} options={{ title: 'Modeller' }} />
    </Tab.Navigator>
  );
}

export default function App() {
  const [splashVisible, setSplashVisible] = useState(true);

  return (
    <GestureHandlerRootView style={styles.root}>
      <SafeAreaProvider>
        <AppProvider>
          <NavigationContainer theme={navigationTheme}>
            <StatusBar style="light" />
            <Stack.Navigator
              initialRouteName="Main"
              screenOptions={{ headerShown: false, cardStyle: { backgroundColor: colors.background } }}
            >
              <Stack.Screen name="Main" component={MainTabs} />
              <Stack.Screen
                name="Explanation"
                component={ExplanationScreen}
                options={{ presentation: 'modal', ...TransitionPresets.ModalPresentationIOS }}
              />
              <Stack.Screen
                name="Profile"
                component={ProfileScreen}
                options={{ presentation: 'modal', ...TransitionPresets.ModalPresentationIOS }}
              />
            </Stack.Navigator>
          </NavigationContainer>
          {splashVisible ? <SplashScreenOverlay onFinish={() => setSplashVisible(false)} /> : null}
        </AppProvider>
      </SafeAreaProvider>
    </GestureHandlerRootView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  tabLabel: { fontSize: 11, fontWeight: '700' },
});
