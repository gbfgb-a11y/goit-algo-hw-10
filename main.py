import random
import pulp
import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as spi



# Завдання 1
# Лінійне програмування

def production_optimization():
    # Створення задачі максимізації
    model = pulp.LpProblem("Drink_Production", pulp.LpMaximize)

    # Змінні
    lemonade = pulp.LpVariable("Lemonade", lowBound=0, cat="Integer")
    juice = pulp.LpVariable("Fruit_Juice", lowBound=0, cat="Integer")

    # Цільова функція
    model += lemonade + juice, "Maximize total drinks"

    # Обмеження ресурсів
    model += 2 * lemonade + 1 * juice <= 100, "Water"
    model += 1 * lemonade <= 50, "Sugar"
    model += 1 * lemonade <= 30, "Lemon_Juice"
    model += 2 * juice <= 40, "Fruit_Puree"

    # Розвязання
    model.solve()

    return {
        "Lemonade": int(lemonade.value()),
        "Fruit Juice": int(juice.value()),
        "Total": int(lemonade.value() + juice.value())
    }


# Завдання 2
# Метод Монте-Карло

def f(x):
    return x ** 2


def monte_carlo_integral(func, a, b, n=100_000):
    x_random = np.random.uniform(a, b, n)
    y_random = func(x_random)
    integral = (b - a) * np.mean(y_random)
    return integral


def plot_function(a, b):
    x = np.linspace(a - 0.5, b + 0.5, 400)
    y = f(x)

    plt.plot(x, y, 'r', linewidth=2)
    ix = np.linspace(a, b)
    iy = f(ix)
    plt.fill_between(ix, iy, color='gray', alpha=0.3)

    plt.axvline(x=a, color='gray', linestyle='--')
    plt.axvline(x=b, color='gray', linestyle='--')
    plt.title("Інтегрування f(x) = x²")
    plt.grid()
    plt.show()


if __name__ == "__main__":
    # Завдання 1 
    result = production_optimization()
    print("Оптимізація виробництва:")
    print(result)

    # Завдання 2 
    a, b = 0, 2

    monte_carlo_result = monte_carlo_integral(f, a, b)
    quad_result, error = spi.quad(f, a, b)

    print("\nМетод Монте-Карло:", monte_carlo_result)
    print("Аналітичне значення (quad):", quad_result)
    print("Похибка quad:", error)

    plot_function(a, b)
