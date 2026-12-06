## Constants

| Symbol                 | Quantity                                 |
| ---------------------- | ---------------------------------------- |
| $$m_o$$                | Ball mass                                |
| $$m_b$$                | Bar mass                                 |
| $$a$$                  | Ball radius                              |
| $$l$$                  | Rod half-length                          |
| $$J_o = \frac{2}{5} m_o a^2$$   | Planar moment of inertia of ball         |
| $$J_b = \frac{1}{3} m_b (2l)^2$$| Planar moment of inertia of bar          |
| $$\theta$$             | Bar angular displacement                 |
| $$\phi$$               | Ball roll angle                          |
| $$\mu$$                | Coefficient of friction b/w ball and bar |
| $$N$$                  | Normal force                             |
| $$g$$                  | Gravitational acceleration               |
| $$k$$                  | Motor bearing friction                   |
| $$i$$                  | Current                                  |
| $$u$$                  | Supplied voltage                         |
| $$D$$                  | Duty cycle                               |
| $$L$$                  | Motor coil inductance                    |
| $$R$$                  | Motor coil resistance                    |
| $$K_t$$                | Motor torque constant                    |
| $$K_e$$                | Motor back e.m.f. constant               |
| $$\tau_{m} = K_t i$$   | Motor torque                             |

- Motor is considered to be powered by DC. 
- Voltage modulation performed through PWM signals.

![[Pasted image 20261022225233.png|System representation]]

## Equations of motion

### Ball

![[Pasted image 20261022225719.png]]

Start with the position of the ball on the bar. 

$$
\vec{r} = r\,\vec{e_r}(\theta)
$$

Differentiate twice to get acceleration.

$$
\ddot{\vec{r}} = (\ddot{r} - r\dot{\theta}^2)\, \vec{e_r}(\theta) + (r\ddot{\theta} + 2\dot{r}\dot{\theta})\, \vec{e_\theta}(\theta)
$$

This can be used to find the forces acting on the center of this homogenous ball using Newton's Second Law of Motion.

$$
\begin{align}
\ddot{r} - r\dot{\theta} &= \frac{\mu N}{m_o} - g \sin{\theta} \\
r\ddot{\theta} + 2\dot{r}\dot{\theta} &= \frac{N}{m_o} - g \cos{\theta}
\end{align}
$$

Next, again using Newton's Second Law for angular momentum, we can identify how the ball rolls.

$$
\ddot{\phi} = \frac{\mu N a}{J_o}
$$

Next, for the bar itself. 
![[Pasted image 20261022230651.png]]

Since the bar only rotates, only the angular momentum equation is required.

$$
\ddot{\theta} = \frac{\tau_m - Nr}{J_b} = \frac{K_t i - k\dot{\theta} - Nr}{J_b}
$$

This is paired with the equation for a DC-motor model, as follows.

$$
\ddot{i} = \frac{u - Ri - K_e\dot{\theta}}{L}
$$

Putting all equations together and re-arranging in state-space form: 

$$
\begin{align}
\ddot{r}  &= r\dot{\theta}^2 + \frac{\mu N}{m_o} - g \sin{\theta} \\
\ddot{\theta} & = \frac{K_t i - k\dot{\theta} - Nr}{J_b} \\
\ddot{i} &= \frac{u - Ri - K_e\dot{\theta}}{L} \\
\ddot{\phi} &= \frac{\mu N a}{J_o}
\end{align}
$$

Where, 

$$
\frac{N}{m_o} = n = r\ddot{\theta} + 2\dot{r}\dot{\theta} + g \cos{\theta}
$$

In order to keep the ball on the bar (always in contact), $N > 0$. Therefore, it must be ensured that:

$$
r\ddot{\theta} + 2\dot{r}\dot{\theta} + g \cos{\theta} > 0
$$

This may therefore have an effect on the control system parameters that are chosen, and most likely $K_p$ (proportional factor) of the PID controller would have to be kept lower than the threshold that leads to $N = 0$. 

In order to get an equation for $\ddot{\theta}$, the equation for $N$ must be substituted in the second state equation, giving us:

$$
\ddot{\theta} = \frac{K_t i - k\dot{\theta} - m_or\,(2\dot{r}\dot{\theta}+g\cos{\theta})}{J_b + m_o r^2}
$$