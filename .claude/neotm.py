# Part-1 finished

# ★★★ neotm.py = neot.py + MEMORY + CONTROLLER. Every change is marked with ★. ★★★
#   ★ NEW      = a line or block that did not exist in neot.py
#   ★ CHANGED  = a line that was edited; the old version is kept in a comment next to it ("was: ...")
# Summary of the changes:
#   1. MEMORY = 32: the size of the memory h.
#   2. NEOT -> NEOTM: the rule, background and mix networks read [s; h] instead of s, and a GRU cell
#      updates h from [s; E] (the rules' total effect, never the raw command). forward returns (change, h_next).
#   3. as_seqs and predict (new): roll h through the data in time order, starting from h = 0.
#   4. train_neot trains on 32-step chunks of episodes instead of random single transitions.
#   5. error, accuracy, fit_theta, new_rule_stage and fine_tune use predict, so repair works with memory.
#   6. PlainRNN (new): the recurrent baseline, repaired only by fine-tuning.
#   7. Part 8 (new): the controller a = tanh(U [z; h] + b), dream rollouts, real rollouts and CMA-ES.


import copy # Lets us make full copy of objects
import gymnasium as gym # Has half cheetah simulator 
import numpy as np  # handles arrays 
import torch # Pytorch is the neural network library 
import torch.nn as nn # has network building blocks like linear layer, activation function etc 
import torch.nn.functional as F # this imports a tool-box of ready-made math functions from pytorch and gives it the short name F. F only holds functions, no weights. Hand them numbers and they hand an answer back 


JOINTS = ["back thigh", "back shin","back foot", "front thigh", "front shin", "front foot"] # Names of the 6 motors, in the order the simulator expects them. 
N_JOINTS = 6 # Number of elements in Joints 
STATE = 17  # Each observation of the robot is 17 numbers . 0-7 positions and 8-16 are velocities
EPISODE = 200 # Each recording runs for 200 steps and then starts over
MEMORY = 32 # ★ NEW: the size of the memory h (32 numbers)


# The below is the list of ways we would break the robot on purpose. this is name:instructions pair. 
# dict(gear={0: 0.0}) is equivalent to {"gear": {0:0.0}}. Kind of edit is gear  and the inner box says which motor and what to multiply its gear with 
# "weak50_3": dict(gear={3: 0.5}), means the front thigh at half strength . 
# "swap_0_3": dict(swap=(0, 3)), means the wires of motor 0 (back thigh) and motor 3 (front_thigh) are crossed. When you command the back thigh, the front 
#thigh moves and the other way around.
CHANGES = {
    "disable_0": dict(gear={0: 0.0}),
    "disable_1": dict(gear={1: 0.0}),
    "disable_2": dict(gear={2: 0.0}),
    "disable_3": dict(gear={3: 0.0}),
    "disable_4": dict(gear={4: 0.0}),
    "disable_5": dict(gear={5: 0.0}),
    "weak50_3": dict(gear={3: 0.5}),
    "swap_0_3": dict(swap=(0, 3)),
}

# Given a name of a change, and it tells you what motor that change touches. 
def changed_joints(name): 
    change = CHANGES[name]
    if "swap" in change: 
        return list(change["swap"])
    else: 
        return list(change["gear"])


# Given motor numbers, return where each motor's angle and speed sit in the state.
def sensors_of(joints): 
    dims = [] 
    for j in joints:
        dims += [2 + j, 11 + j]
    return dims 

# Give one recording its own physics (motor strength, damping, friction) so theta can learn what they mean. rng is the seed of the random number
def randomise_physics(env, rng):
    # Get MuJoCo's raw description of the robot. Changing numbers here changes the physics.
    m = env.unwrapped.model
    # Motor strength: multiply each of the 6 motors' gear by its own random number from 0.3 to 1.3.
    m.actuator_gear[:, 0] *= rng.uniform(0.3, 1.3, N_JOINTS)
    # Joint damping: skip the 3 body entries, keep at least 0.1, then scale each joint by 0.5x to 2x.. DAMPING IS RESISTANCE TO SWINGING, max because we do not need other than 0.1
    m.dof_damping[3:] = np.maximum(m.dof_damping[3:], 0.1) * rng.uniform(0.5, 2.0, N_JOINTS)
    # Friction: one random scale (0.5x to 1.5x) for every shape, so the whole world gets slipperier or grippier.
    m.geom_friction[:, 0] *= rng.uniform(0.5, 1.5)






# Need to review 


 # Run the robot for n_episodes and record every step (state, action, next state, episode number).
def record_play(n_episodes, seed, change=None, randomise=False):
    # One seeded random generator, so the same seed always gives the same data.
    rng = np.random.default_rng(seed)
    # Empty lists for states, actions, next states and episode numbers.
    S = [] 
    A = []
    S2 = [] 
    E = [] 
    # One pass per episode.
    for ep in range(n_episodes):
        # A fresh simulator, so changes from the last episode don't pile up.
        env = gym.make("HalfCheetah-v5")
        # MuJoCo's physics settings for this robot (not the neural network).
        model = env.unwrapped.model
        # Which command each motor receives: normally [0, 1, 2, 3, 4, 5].
        order = np.arange(N_JOINTS)
        # Training only: give this episode its own motor strength, damping and friction.
        if randomise:
            randomise_physics(env, rng)
        # Testing only: break the robot on purpose.
        if change is not None:
            # Disable or weaken: multiply each listed motor's gear by its scale.
            for j, scale in CHANGES[change].get("gear", {}).items():
                model.actuator_gear[j, 0] *= scale
            # Swap: cross two motors' wires by exchanging their places in order.
            if "swap" in CHANGES[change]:
                i, j = CHANGES[change]["swap"]
                order[[i, j]] = order[[j, i]]
        # Start the episode and get the first state.
        obs, _ = env.reset(seed=int(rng.integers(1 << 31)))
        # Odd episodes use smooth waves, even episodes use random commands.
        scripted = ep % 2 == 1
        # Each joint's wave: size, speed and starting point.
        amp = rng.uniform(0.3, 1, N_JOINTS)
        freq = rng.uniform(0.5, 3, N_JOINTS)
        phase = rng.uniform(0, 2 * np.pi, N_JOINTS)
        # The first random command, and how many more steps to keep it.
        action = rng.uniform(-1, 1, N_JOINTS)
        hold = 0
        # ---------- NEW FROM HERE ----------
        # Run the robot for 200 steps.
        for t in range(EPISODE):
            if scripted:
                # The wave's value right now: amp x sin(2π x freq x time + phase).
                wave = amp * np.sin(2 * np.pi * freq * t * env.unwrapped.dt + phase)
                # Add a little noise, then keep it inside the legal range -1 to 1.
                action = np.clip(wave + rng.normal(0, 0.1, N_JOINTS), -1, 1)
            elif hold == 0:
                # Random episode, and the old command has run out: pick a new one.
                action = rng.uniform(-1, 1, N_JOINTS)
                # Keep it for 1 to 5 steps so the joints have time to move.
                hold = int(rng.integers(1, 6))
            # Count down one step (never below 0).
            hold = max(0, hold - 1)
            # Send the command through order. After a swap, the motors get each other's commands.
            next_obs, _, _, _, _ = env.step(action[order])
            # Save this transition. copy() stores a snapshot of the action.
            S.append(obs)
            A.append(action.copy())
            S2.append(next_obs)
            E.append(ep)
            # The next step starts where this one ended.
            obs = next_obs
    # Turn the lists into arrays. PyTorch expects float32 numbers.
    return (np.array(S, np.float32), np.array(A, np.float32), np.array(S2, np.float32), np.array(E))



# Scaling numbers for the 17 state values, measured once from the healthy robot.
class Norm: 

    # Runs once when you write Norm(s, s2), and stores the scaling numbers.
    def __init__(self, s, s2): 

        # the change in each number over one step. This is what the model predicts. s2 is the next state and s1 is the initial state. 
        delta = s2 - s 

        # the average of each of the 17 state numbers. takes average across a column
        self.mean = s.mean(0)

        # How spread out each one is (across the column). The tiny 1e-6 stops us ever dividing by zero.
        self.std = s.std(0) + 1e-6

        # How spread out each one-step change is. This sets the size of what the model outputs.
        self.delta_std = delta.std(0) + 1e-6

        # The scoring rule: a predicted number counts as correct if it's within half a typical step. tol is here for tolerance
        # 0 here means go down the rows, so you get one answer per column.
        self.tol = 0.5 * np.median(np.abs(delta), 0) + 1e-6
    
    # Turn a raw state into the model's input: centre it, then scale it. torch.from_numpy turns a numpy array into a pytorch tensor
    def x(self, s):

        return torch.from_numpy((s - self.mean) / self.std)
    
    # Turn a raw transition into the model's target: the change, scaled. torch.from_numpy turns a numpy array into a pytorch tensor.
    def y(self, s, s2):

        return torch.from_numpy((s2 - s) / self.delta_std)



# The NEO-T world model. nn.Module lets PyTorch track, train, copy and save everything inside it.
class NEOTM(nn.Module): # ★ CHANGED: was "class NEOT". NEO-T with memory.

    # Set up the model. n_episodes: number of recorded episodes (each gets its own theta settings).
    # spare: extra rule slots not linked to any motor. code_dim: length of each rule vector.
    # theta_dim: length of each rule's settings.
    # effect_dim: size of each motor's effect.
    # hidden: width of the hidden layers.
    # ★ memory_dim: size of the memory h.
    def __init__ (self, n_episodes, spare=2, code_dim = 16, theta_dim = 2, effect_dim = 64, hidden = 256, memory_dim = MEMORY): # ★ CHANGED: added memory_dim
        # Run nn.Module's own setup first, before adding any layers or parameters.
        super().__init__()
         # Number of rule slots: one per motor (6) plus the spare ones (2), so 8.
        self.slots = N_JOINTS + spare
        self.memory_dim = memory_dim # ★ NEW: remember the memory size
        # The codebook: one learned vector per rule slot (8 x 16), starting random.
        # torch.randn(self.slots, code_dim) = an 8 x 16 table of random numbers from a standard normal (mean 0, spread 1)
        self.codes = nn.Parameter(torch.randn(self.slots, code_dim))

        # ★ NEW: wherever the networks read the state s, they now read [s; h], which is 17 + 32 = 49 numbers.
        zin = STATE + memory_dim

        # Size of the rule network's input: rule vector (16) + its settings (2) + [s; h] (49) + one motor command (1) = 68.
        rule_in = code_dim + theta_dim + zin + 1 # ★ CHANGED: was code_dim + theta_dim + STATE + 1
         
        # The shared rule network: one network that every rule uses. It turns (rule, settings, state, command) into an effect.
        self.rule = nn.Sequential(
             # First layer: 36 inputs to 256 hidden units, then the SiLU activation (a smooth version of ReLU).
            nn.Linear(rule_in, hidden), nn.SiLU(),
            # Second layer: 256 to 256, then SiLU again.
            nn.Linear(hidden, hidden), nn.SiLU(),
            # Output layer: 256 to a 64-number effect vector, with no activation, so it can take any value.
            nn.Linear(hidden, effect_dim)
        # End of the rule network.
        )


        # The background network: how the robot moves with no motors pushing (gravity, momentum, friction).
        self.background = nn.Sequential(
            # Input: the state (17) plus the background's own settings (2) = 19, to 256 hidden units, then SiLU.
            nn.Linear(zin + theta_dim, hidden), nn.SiLU(), # ★ CHANGED: was STATE + theta_dim (now [s; h] + settings = 51)
            # Second layer: 256 to 256, then SiLU.
            nn.Linear(hidden, hidden), nn.SiLU(), 
            # Output: 256 to 17, one predicted change for each state number.
            nn.Linear(hidden, STATE), 
        # End of the background network. 
        )
        
        """ 
        Note: Why it’s separate: the rule network only handles what the motors cause. 
        Everything that happens without them, like the body falling or sliding forward, goes here.
        Keeping the two apart is what lets a dead motor contribute exactly nothing later: its effect is zero, and only the background is left.
        """

        # The mix network: turns the motors' combined effect into a change in the robot's state.
        self.mix = nn.Sequential(

            # input: the state (17) plus the summed effect of all motors (64) = 81, to the hidden 256 units, then SiLU.
            nn.Linear (zin + effect_dim, hidden), nn.SiLU(), # ★ CHANGED: was STATE + effect_dim (now [s; h] + effect = 113)
            # Second layer: 256 to 256, then SiLU.
            nn.Linear(hidden, hidden), nn.SiLU(),
            # Third layer: 256 to 256, then SiLU. Mix is one layer deeper than the other two networks.
            nn.Linear(hidden, hidden), nn.SiLU(), 
            # Output: 256 to 17, the motor-driven change for each state number.
            nn.Linear(hidden, STATE),
        # End of the mix network.
        )


        # Learned settings for every recorded episode: for each episode, 2 numbers per rule slot (8) plus 2 for the background, so 5 x 9 x 2. Starts at zero.
        self.theta_per_episode = nn.Parameter(torch.zeros(n_episodes, self.slots + 1, theta_dim))
        # The setting used when none are passed in (9 X 2). A buffer is saved with the model but not trained. As a buffer it is saved in the model file but never changed by training.
        self.register_buffer("theta", torch.zeros(self.slots + 1, theta_dim))
        # The link table: which rule each motor uses. It starts as [0, 1, 2, 3, 4, 5], so motor j uses rule j. A buffer, so it is saved but only repair changes it.
        self.register_buffer("link", torch.arange(N_JOINTS))

        # ★ NEW: the memory. A GRU cell whose input is [s; E]: the state and the rules' total effect.
        # It never sees the raw command, so actions reach the future only through the rules.
        self.memory = nn.GRUCell(STATE + effect_dim, memory_dim)

    # Predict the state change. s: scaled states (batch x 17). a: motor commands (batch x 6).
    # ★ h: the memory (batch x 32). Returns (predicted change, next memory).
    # theta and link are optional: pass them to override the model's stored settings or links.
    def forward(self, s, a, h, theta=None, link =None): # ★ CHANGED: added h
        # how many transitions are in this batch. 
        batch = len(s) 

        # Use the links passed in, or the model's stored link table if none were given.
        if link is None:
            link = self.link 
        else:
            pass
        
        # At test time and in repair, there is one stored table (9 x 2). expand repeats it once per transition
        # without copying memory; batch is the new front dimension, and each -1 keeps a size (9 and 2) as it is.
        # PyTorch lines up your numbers with the tensor’s dimensions from the right.
        if theta is None:
            th = self.theta.expand(batch, -1, -1)
        else:
            th = theta

        # One row per motor (6 x 8), with a 1 in the column of the rule it uses. -1 is clamped to 0 first, since one_hot can't take -1. 
        # link.clamp(min=0) replace anything below 0 with 0
        #F.one_hot ([], self.slots) turns each number into a row of 8 zeros with a single 1 at the number's position
        # .float() converts the grid from whole numbers to decimals.
        w = F.one_hot(link.clamp(min=0), self.slots).float()

        # Zero the rows of motors with no rule (link -1), undoing the clamp, then repeat for the batch (batch x 6 x 8).
        #link>= 0 asks for which motor has a rule 
        # .float turns True/False into 1/0 
        # [:, None] stands that list upright from shape 6 to shape 6* 1 , so there is one number per row 
        # multiplying by w gives a 0 vector for motors which do not have rules and otherwise you have with 1 
        #expand gives batch* 6* 8 
        w = (w * (link >= 0).float()[:, None]).expand(batch, -1, -1)


        # Look up each motor's rule vector (batch x 6 x 16). A dead motor gets all zeros.
        #multiplying the codebook with each motor you get the rule to understand it 
        chosen_code = w @ self.codes # @ is matrix multiplication.


        # Each motor's rule setting for this transition (batch * 6 * 2). The first 8 rows of th are the rule slots (the background's) is left out.
        # w is which rule should be assigned to each motor batch * 6 * 8 
        # th is each rule's settings (batch * 8 * 2)
        # so chosen theta is each rules setting simply 
        chosen_theta = w@th[:, :self.slots] 

        # Give every motor its own copy of the state: batch x 17 becomes batch x 6 x 17.
        # s[:, None] means add dimension after the first dimension and follow with the rest 
        #then you have batch* 1* 17
        #expand so you then have batch * n joints = 6 * 17 
        # and expand repeats a tensor along a size-1 dimension to make it bigger, by reusing the same numbers instead of copying them in memory
        zh = torch.cat([s, h], -1) # ★ NEW: the state and the memory joined, [s; h] (batch x 49)
        state = zh[:, None].expand(-1, N_JOINTS, -1) # ★ CHANGED: was s[:, None]..., now every motor gets [s; h]

        # Join rule vector (16) + settings (2) + [s; h] (49) into one 67-number input per motor (batch x 6 x 67).
        # -1 means to glue along the last dimension. with torch.cat, every dimension except the one you glue must match exactly. values need not 
        x = torch.cat([chosen_code, chosen_theta, state], -1)

        # Each motor's command as its own number (batch x 6 becomes batch x 6 x 1).
        # keep all the dimensions of the earlier and just add one more to the end 
        # This is just actions ok
        # ★ CHANGED: was on = a[..., None]. An unlinked motor's command is zeroed first, so its "on" row equals its
        # "off" row and changing that command can't change anything, bit for bit (needed for the unit test).
        on = (a * (link >= 0).float())[..., None]

        # The same shape, but all zeros: the "motor at rest" version, used in the next piece.
        #zeros like makes a new tensor with the same shape as on filled with zeros. 
        off = torch.zeros_like(on)

        # Run the rule network with the real commands and with zero commands, and subtract: what each motor's command caused (batch x 6 x 64).
        effect = self.rule(torch.cat([x, on], -1)) -self.rule(torch.cat([x, off], -1 ))

        # Multiply by 1 for motors linked to a rule and 0 for unlinked ones (link -1), so an unlinked motor's effect is exactly zero.
        # w.sum(-1, ..) means add up each row along the last dimension -1 
        # keepdim = True means that in summing do not remove that dimension keep it though as set to 1 
        # multiplying is 3 * 2 and 3* 1 because 2 * 1 is stretched to 3* 
        # * is the hadamard element wise product 
        effect = effect * w.sum(-1, keepdim= True)

        # Add up the 6 motors' effects into one total per transition (batch x 64).
        total = effect.sum(1)

        # Motion without the motors: the background network reads the state plus the background's own settings (row 9 of th) (batch x 17).
        # this is taking the theta settings for the background no rule ok which is row 8 = self.slots
        passive = self.background(torch.cat([zh, th[:, self.slots]], -1)) # ★ CHANGED: s -> zh

        # Motion caused by the motors: mix with the real total effect minus mix with zero effect, so no motor activity gives exactly zero (batch x 17).
        driven = self.mix(torch.cat([zh, total], -1)) - self.mix(torch.cat([zh, torch.zeros_like(total)], -1)) # ★ CHANGED: s -> zh

        # ★ NEW: the next memory, from the state and the total effect E only (never the raw command).
        h_next = self.memory(torch.cat([s, total], -1), h)

        # The predicted (scaled) change in the state: background motion plus motor-driven motion. ★ CHANGED: also return h_next.
        return passive + driven, h_next


# ★ NEW: split flat recordings into sequences, so the memory can be rolled through them in time order.
# All recordings are whole 200-step episodes, and repair segments are the first n (<= 200) steps of one episode, so:
# several whole episodes -> one row per episode; anything else -> one contiguous sequence.
def as_seqs(x):
    n = len(x) # how many transitions
    if n > EPISODE and n % EPISODE == 0: # several whole episodes
        return x.reshape(n // EPISODE, EPISODE, *x.shape[1:]) # one row per episode (episodes x 200 x ...)
    return x.reshape(1, n, *x.shape[1:]) # otherwise one sequence (1 x n x ...)


# ★ NEW: the model's predicted scaled changes for recorded data, flat (n x 17) in the original order.
# h starts at 0 at the start of each sequence and is carried forward; the input is always the real state (teacher forcing).
def predict(model, N, s, a):
    Z = torch.from_numpy(((as_seqs(s) - N.mean) / N.std).astype(np.float32)) # scaled states as sequences (B x T x 17)
    A = torch.from_numpy(as_seqs(a)) # commands as sequences (B x T x 6)
    h = torch.zeros(Z.shape[0], model.memory_dim) # memory starts at zero for every sequence
    out = [] # one prediction per time step
    for t in range(Z.shape[1]): # walk forward in time
        dz, h = model(Z[:, t], A[:, t], h) # predict step t and carry the memory forward
        out.append(dz) # keep the prediction
    return torch.stack(out, 1).reshape(-1, STATE) # back to flat order (sequence by sequence, step by step)


# Train NEO-T. model: an untrained NEOT. N: the normaliser. s, a, s2: recorded states, commands, next states.
# episode: which episode each transition came from. steps: how many training steps. seed: makes the run repeatable.

def train_neot(model, N , s, a , s2, episode, steps, seed = 0): 

    # Fix PyTorch's random numbers, so the same seed always picks the same batches. this methods sets the starting point of Pytorch's number generator. 
    torch.manual_seed(seed)
    # Inputs and targets as tensors: X = scaled states, A = commands, Y = scaled changes (what the model must predict).
    X, A, Y = N.x(s), torch.from_numpy(a), N.y(s, s2)
    # Each transition's episode number as a tensor, so it can be used to look up that episode's theta.
    E = torch.from_numpy(episode)
    # The optimizer: Adam, learning rate 0.001, updating everything trainable (codes, all network weights, theta_per_episode).
    # model.parameters hands the optimizer every trainable number in the model which would include the codebook and the wieghts and biases of the rul. background and mix netwroks 
    # torch.optim.Adam is the update class object. use this to run the updates. A smarter form of gradient descent. and lr is the learning rate
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Learning-rate schedule: start at 0.001 and lower it smoothly along a cosine curve to about 0 by the last step.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    # ★ NEW: the same data as whole episodes (episode x 200 x ...), so chunks can be cut from inside one episode.
    X, A, Y = X.reshape(-1, EPISODE, STATE), A.reshape(-1, EPISODE, N_JOINTS), Y.reshape(-1, EPISODE, STATE)
    E = E.reshape(-1, EPISODE)[:, 0] # ★ NEW: one episode number per episode

    # One training step per loop, steps times (30,000 in check4).
    for t in range(steps):
        # ★ CHANGED: was 512 random single transitions. Now 16 chunks of 32 steps (still 512 transitions):
        # 16 random episodes, a random start inside each, and the 32 time steps that follow it.
        e = torch.randint(0, len(X), (16,)) # ★ NEW: which episodes
        i = torch.randint(0, EPISODE - 32 + 1, (16,))[:, None] + torch.arange(32) # ★ CHANGED: the chunks' time steps (16 x 32)
        # Look up each chunk's own episode settings (16 x 9 x 2).
        th = model.theta_per_episode[E[e]] # ★ CHANGED: was E[i]
        h = torch.zeros(16, model.memory_dim) # ★ NEW: the memory starts at zero at the start of each chunk
        preds = [] # ★ NEW: one prediction per step of the chunk
        for k in range(32): # ★ NEW: walk through the chunk in time order
            dz, h = model(X[e, i[:, k]], A[e, i[:, k]], h, theta=th) # ★ NEW: real state in (teacher forcing), memory carried forward
            preds.append(dz) # ★ NEW
        # Loss = prediction error on the batch + a small penalty that keeps theta from growing too large.
        # Mse loss between model prediction and the true Y +
        # every theta number squared (element wise square). .mean averages them . and by multiplying it by 0.001 we have a small penalty with repsct to predcition error
        loss = F.mse_loss(torch.stack(preds, 1), Y[e[:, None], i]) + 1e-3 * (th ** 2).mean() # ★ CHANGED: was model(X[i], A[i], theta=th) vs Y[i]

        # clear the gradients left over from the previous step (PyTorch adds new ones on top otherwise).
        opt.zero_grad()
        # Backpropogation for every parameter, ork out which way to mve it to lower this loss. 
        loss.backward() 
        # Adam moves every parameter one small step in that direction.
        opt.step()
        # Lower the learning rate a little along the cosine curve 
        schedule.step()
        #Every 5,000 steps, print the step number and the current loss, so you can watch training progress.

        if t % 5000 == 0:
            print(f"step {t:6d}  loss {loss.item():.4f}", flush=True)
        
    # After all steps, hand back the trained model 
    return model 

# How wrong the model is on some data: mean squared error between predicted and real scaled changes.
# It uses the model's current theta and links (the world it's set up for). Repair tries to lower this number.
# It’s the same calculation as the training loss, without the theta penalty, and it takes raw recorded data.
def error(model, N, s, a, s2): 
    return F.mse_loss(predict(model, N, s, a), N.y(s,s2)) # ★ CHANGED: was model(N.x(s), torch.from_numpy(a)); now the memory is rolled through the data

# Fit only the theta rows listed in parts (e.g. [3] for rule slot 3, or all 9 rows), leaving everything else fixed.
def fit_theta(model, N , s, a, s2, parts, steps=100): 
    # Pick up to 256 evenly spaced transitions from the data (all of them if there are fewer).
    # len(s): how many transitions there are.
    # min(len(s), 256): how many to pick, 256 or all of them if there are fewer.
    # np.linspace(start, stop, n): n numbers evenly spaced from start to stop, including both ends. Here it’s from row 0 to the last row, len(s) - 1.
    # .astype(int): linspace can give decimals like 3.9, so this turns them into whole row numbers (it cuts off the decimals).
    # ★ CHANGED: the two lines below are switched off. The memory needs transitions in time order, so the data is
    # used whole instead of picking 256 evenly spaced transitions.
    # keep = np.linspace(0, len(s) - 1, min(len(s), 256)).astype(int)
    # s, a, s2 = s[keep], a[keep], s2[keep]
    # A real copy of the model's current settings (9 x 2): the fixed starting point, also used to restore the model at the end.
    start = model.theta.clone()
    # A second copy, which will be adjusted. requires_grad_(True) tells PyTorch to compute gradients for it.
    theta = start.clone().requires_grad_(True)
    # One number per theta row (9 x 1), all 0 for now. 8 rule slots + 1 backgorund
    mask = torch.zeros(model.slots + 1, 1)
    # Set the rows being fitted to 1. For example, parts = [3] means only rule slot 3's settings may change.
    mask[parts] = 1
    # A new Adam optimizer that may chnage only theta, with a bigger learning rate (0.05) since it's few numbers and few steps. 
    # [theta] means may only change this theta
    opt = torch.optim.Adam([theta], lr=0.05)

    # Repeat the adjustment steps times (100 by default, 400 in check4). _ means the loop counter isn't needed.
    for _ in range(steps):
        # Build the settings table: rows with mask 0 come from start (fixed), rows with mask 1 come from theta (being fitted)
        model.theta = start * (1 - mask) + theta * mask
        # How wrong the model is on the kept transitions with these settings.
        loss = error(model, N, s, a, s2)
        # Clear theta's gradient from the previous step.
        opt.zero_grad()
        # Work out which way each fitted setting should move to lower the error.
        # Each pass of the loop asks: “With the selected theta rows (those in parts) at their current values, and every other theta row kept at start,
        # how wrong are the predictions?” The next lines then nudge only those selected theta rows to make that error smaller.
        loss.backward()
        # Adam nudges only the selected theta rows a small step to lower the error.
        opt.step()
    # After the loop: put the model's settings back exactly as they were. fit_theta never changes the model itself.
    model.theta = start
    # Return the fitted table: selected rows from the fitted theta, the rest from start. detach() drops gradient tracking.
    # Without it, the returned table would still carry gradient history, which wastes memory and can cause errors if it’s stored in the model or saved to a file.
    return start * (1 - mask) + theta.detach() * mask


# The fraction of predicted numbers that are close enough to the real ones. dims: optionally, score only these state numbers.
def accuracy(model, N, s, a, s2, dims= None): 
    #Only measuring, not training: skips gradient tracking (faster, less memory). 
    with torch.no_grad(): 
        # The model's predicted scaled change for every transition, as a NumPy array (n x 17).
        pred = predict(model, N, s, a).numpy() # ★ CHANGED: was model(N.x(s), torch.from_numpy(a)).numpy()

    # Turn the prediction back into a raw next state and check each number: True if it's within its tolerance of the real one.
    within = np.abs(s + pred * N.delta_std - s2) < N.tol

    # The share of True values: over all 17 numbers, or only the columns in dims.
    if dims is None: 
        return float(within.mean())
    else: 
        return float(within[:, dims].mean())

# ============================================================
# PART 6: REPAIR
# Given a few transitions from the broken robot, fix the model
# with the cheapest change that works:
#   Stage 1: relink   - rewire motors to different rules (or none)
#   Stage 2: theta    - refit one rule's settings at a time
#   Stage 3: new rule - add a new rule in a spare slot
#   Stage 4: fine-tune - last resort
# ============================================================

# ------------------------------------------------------------
# STAGE 1: RELINK
# Try pointing each motor at a different rule, or at no rule.
# Keep the best single rewiring if it helps enough, then repeat.
# If the best rewiring is "no rule", first check whether refitting
# that rule's settings explains the data better (a weaker motor
# should be a theta change, not a dead motor).
# ------------------------------------------------------------

# m: the model copy being repaired. s, a, s2: the few broken-robot transitions.
# accept: the rule for "is this fix good enough?" (defined in repair). changed: a set that collects the blamed motors.
def relink_stage(m, N, s, a, s2, accept, changed):
    # Up to 6 rounds. Each round keeps at most one rewiring, so several can be fixed (a swap needs two).
    for _ in range(N_JOINTS):
        # Measuring only: no gradient tracking.
        with torch.no_grad():
            # The error right now, before trying anything this round: the MSE of the model being repaired on the
            # broken-robot data, using m's current links and settings. .item() turns it into a plain number like 0.25.
            base = error(m, N, s, a, s2).item()
        # The best rewiring found so far this round: none yet.
        best = None
        # Try every motor j (0-5)...
        for j in range(N_JOINTS):
            # ...with every option k: rules 0-5, or -1 for "no rule".
            for k in list(range(N_JOINTS)) + [-1]:
                # Skip the option motor j already uses: that wouldn't be a change.
                if k == int(m.link[j]):
                    continue
                # Remember motor j's current rule, so the change can be undone after testing it.
                old = int(m.link[j])
                # Try it: point motor j at option k.
                m.link[j] = k
                # Measure the error with this rewiring.
                with torch.no_grad():
                    e = error(m, N, s, a, s2).item()
                # Undo it, so every option is tested starting from the same wiring.
                m.link[j] = old
                # Keep it if it's the lowest error so far this round: (error, motor, option).
                if best is None or e < best[0]:
                    best = (e, j, k)
        # NEW: if the best rewiring is "motor -> no rule", also try keeping the link and refitting that rule's settings.
        # A weaker motor should be a theta change, not a dead motor.
        if best is not None and best[2] == -1 and len(s) >= 2:
            # The motor, and the rule it uses now.
            j = best[1]
            k = int(m.link[j])
            # Fit only that rule's settings, test them, then undo.
            th = fit_theta(m, N, s, a, s2, [k])
            saved = m.theta
            m.theta = th
            with torch.no_grad():
                e = error(m, N, s, a, s2).item()
            m.theta = saved
            # If the refit beats unlinking and clearly helps, keep the refit instead, and go to the next round.
            if e < best[0] and accept(e, base):
                m.theta = th
                changed.add(j)
                continue
        # If nothing was tried, or the best rewiring doesn't clearly beat base, stop: no more rewiring helps.
        if best is None or not accept(best[0], base):
            break
        # Otherwise keep the best rewiring for real...
        m.link[best[1]] = best[2]
        # ...and record that this motor was involved in the change.
        changed.add(best[1])


# ------------------------------------------------------------
# STAGE 2: THETA
# Try refitting the settings of one rule (or the background) at a time.
# Keep the best refit if it helps enough, then repeat with the others.
# ------------------------------------------------------------

def theta_stage(m, N, s, a, s2, accept, changed):
    # Rows already refitted in this stage. Each row is refitted at most once.
    fitted = set()
    # Up to 7 rounds: the 6 motors' rules plus the background.
    for _ in range(N_JOINTS + 1):
        # The error to beat this round.
        with torch.no_grad():
            base = error(m, N, s, a, s2).item()
        # The rules some motor actually uses right now (unlinked motors' -1 left out), in order.
        in_use = sorted({int(k) for k in m.link if int(k) >= 0})
        # The best refit found so far this round: none yet.
        best = None
        # Candidates: every rule in use, plus the background's row (m.slots = 8).
        for k in in_use + [m.slots]:
            # Skip rows already refitted earlier in this stage.
            if k in fitted:
                continue
            # Fit only row k's settings on the broken-robot data. fit_theta returns them without applying them.
            th = fit_theta(m, N, s, a, s2, [k])
            # Remember the current settings, so they can be put back after testing.
            saved = m.theta
            # Try the refitted settings.
            m.theta = th
            # Measure the error with them.
            with torch.no_grad():
                e = error(m, N, s, a, s2).item()
            # Undo, so every candidate is tested from the same starting settings.
            m.theta = saved
            # Keep it if it's the lowest error so far: (error, row, settings).
            if best is None or e < best[0]:
                best = (e, k, th)
        # Stop if nothing was tried, or the best refit doesn't clearly beat base.
        if best is None or not accept(best[0], base):
            break
        # Otherwise keep the best refit for real, and mark that row as done.
        m.theta = best[2]
        fitted.add(best[1])
        # Blame every motor that uses the refitted rule.
        for j in range(N_JOINTS):
            if int(m.link[j]) == best[1]:
                changed.add(j)
        # If the background was refitted, record it as 6 (meaning "background", not a motor).
        if best[1] == m.slots:
            changed.add(N_JOINTS)


# ------------------------------------------------------------
# STAGE 3: NEW RULE
# If a lot of error is still left, copy the worst joint's rule into a
# free slot, train only that new rule, and keep it if it helps enough.
# ------------------------------------------------------------

# ref: the noise floor. E0: how much the break raised the error at the start.
def new_rule_stage(m, N, s, a, s2, accept, changed, ref, E0):
    # Measuring only: the current error and the current predictions.
    with torch.no_grad():
        base = error(m, N, s, a, s2).item()
        pred = predict(m, N, s, a) # ★ CHANGED: was m(N.x(s), torch.from_numpy(a))
    # If less than 20% of the original extra error is left, the earlier stages explained the change: stop.
    if base - ref <= 0.2 * E0:
        return m
    # Average squared error for each of the 17 state numbers.
    per_dim = ((pred - N.y(s, s2)) ** 2).mean(0)
    # Average error on each joint's own numbers (its angle and speed).
    per_joint = [per_dim[sensors_of([j])].mean().item() for j in range(N_JOINTS)]
    # The joint with the largest error: the one most likely to need a new rule.
    j = int(np.argmax(per_joint))
    # The rule slots some motor uses right now.
    used = {int(k) for k in m.link if int(k) >= 0}
    # The rule slots nobody uses: where the new rule can go.
    free = [k for k in range(m.slots) if k not in used]
    # The rule the worst joint uses now.
    old = int(m.link[j])
    # Give up if that joint is unlinked (no rule to copy) or no slot is free.
    if old < 0 or not free:
        return m
    # The first free slot becomes the new rule.
    new = free[0]
    # Work on a full copy, so the model stays untouched if the new rule doesn't help.
    trial = copy.deepcopy(m)
    # Start the new rule as a copy of the old one: the same code...
    trial.codes.data[new] = trial.codes.data[old]
    # ...and the same settings.
    trial.theta[new] = trial.theta[old]
    # Point the worst joint at the new rule.
    trial.link[j] = new
    # Allow gradients for the codebook (repair switched them off at the start).
    trial.codes.requires_grad_(True)
    # An optimizer for the codebook only.
    opt = torch.optim.Adam([trial.codes], lr=0.01)
    # Every other slot: their codes must not change.
    others = [k for k in range(m.slots) if k != new]
    # 100 steps of training the new rule's code on the broken-robot data.
    for _ in range(100):
        loss = error(trial, N, s, a, s2)
        opt.zero_grad()
        loss.backward()
        # Wipe the other codes' gradients, so only the new rule moves.
        trial.codes.grad[others] = 0
        opt.step()
    # Switch gradients back off.
    trial.codes.requires_grad_(False)
    # Fit the new rule's settings too.
    trial.theta = fit_theta(trial, N, s, a, s2, [new])
    # Measure the error with the new rule.
    with torch.no_grad():
        e = error(trial, N, s, a, s2).item()
    # Keep the new rule only if it clearly helps, and blame that joint.
    if accept(e, base):
        changed.add(j)
        return trial
    # Otherwise return the model unchanged.
    return m


# ------------------------------------------------------------
# HELPER: FINE-TUNE
# Ordinary fine-tuning: train a copy of the whole model on the given data.
# ------------------------------------------------------------

# lr: learning rate. steps: how many training steps (200 by default).
def fine_tune(model, N, s, a, s2, lr, steps=200):
    # Work on a full copy, so the original stays untouched.
    m = copy.deepcopy(model)
    # Allow every parameter to change (repair switched them off).
    for p in m.parameters():
        p.requires_grad_(True)
    # Inputs and targets as tensors, as in train_neot.
    X, A, Y = N.x(s), torch.from_numpy(a), N.y(s, s2)
    # Train everything except the per-episode settings, which only matter for the training episodes.
    params = [p for name, p in m.named_parameters() if name != "theta_per_episode"]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        # ★ CHANGED: was a random batch of 256 transitions. The memory needs them in time order, so every step
        # uses the whole segment, with the memory rolled through it (error does that).
        loss = error(m, N, s, a, s2) # ★ CHANGED: was F.mse_loss(m(X[i], A[i]), Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    # Switch gradients back off.
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ------------------------------------------------------------
# STAGE 4: FINE-TUNE (LAST RESORT)
# Fine-tune on 80% of the data, check on the other 20%,
# and keep it only if the held-out error clearly drops.
# ------------------------------------------------------------

def fine_tune_stage(m, N, s, a, s2):
    # Too little data to hold any out: skip.
    if len(s) < 5:
        return m
    # Hold out the last 20% (at least 1 transition) to check for overfitting.
    held = max(1, len(s) // 5)
    # The held-out error before fine-tuning.
    with torch.no_grad():
        start_e = error(m, N, s[-held:], a[-held:], s2[-held:]).item()
    # The best model so far: the one we started with.
    best_m, best_e = m, start_e
    # Try three learning rates.
    for lr in (1e-4, 3e-4, 1e-3):
        # Fine-tune a copy on the first 80%.
        m2 = fine_tune(m, N, s[:-held], a[:-held], s2[:-held], lr)
        # Its error on the held-out 20%.
        with torch.no_grad():
            e = error(m2, N, s[-held:], a[-held:], s2[-held:]).item()
        # Keep it only if it's the best so far and at least 5% better than before fine-tuning.
        if e < best_e and e < 0.95 * start_e:
            best_m, best_e = m2, e
    return best_m


# ------------------------------------------------------------
# REPAIR: RUN THE STAGES IN ORDER
# Returns the repaired model and the set of blamed motors (6 = background).
# ------------------------------------------------------------

# model: the trained model. s, a, s2: a few broken-robot transitions. ref: the noise floor.
def repair(model, N, s, a, s2, ref):
    # Work on a full copy, so the trained model is never changed.
    m = copy.deepcopy(model)
    # Freeze every parameter. Each stage switches on only what it needs.
    for p in m.parameters():
        p.requires_grad_(False)
    # The blamed motors, filled in by the stages.
    changed = set()
    # E0: how much the break raised the error above the noise floor (at least a tiny number, never 0).
    with torch.no_grad():
        E0 = max(error(m, N, s, a, s2).item() - ref, 1e-9)
    # The test every stage uses: a fix must remove at least 10% of the extra error still left,
    # and at least 5% of the original extra error. This stops repair from chasing noise.
    def accept(new, base):
        return base - new >= 0.1 * max(base - ref, 1e-9) and base - new >= 0.05 * E0
    # Stage 1: rewiring.
    relink_stage(m, N, s, a, s2, accept, changed)
    # How much extra error is left after rewiring.
    with torch.no_grad():
        left = error(m, N, s, a, s2).item() - ref
    # If rewiring removed at least 80% of the extra error, it explained the change: stop here.
    if left < 0.2 * E0:
        return m, changed # ★ CHANGED: was "changedß" (a typo that stopped the file from importing)
    # Stages 2 and 3 need at least 2 transitions: fitting from just one isn't trustworthy.
    if len(s) >= 2:
        theta_stage(m, N, s, a, s2, accept, changed)
        m = new_rule_stage(m, N, s, a, s2, accept, changed, ref, E0)
    # Stage 4: fine-tune, kept only if it clearly helps on held-out data.
    m = fine_tune_stage(m, N, s, a, s2)
    return m, changed



    # ============================================================
# PART 7: THE BASELINE - A PLAIN NETWORK
# An ordinary network with no rules, links or theta inside.
# It is repaired the ordinary way: fine-tuning.
# ============================================================

# A plain network: state + commands in, predicted scaled change out.
class Plain(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        # Three hidden layers of 256, like NEO-T's mix network. Input: 17 state numbers + 6 commands = 23.
        self.net = nn.Sequential(
            nn.Linear(STATE + N_JOINTS, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, STATE),
        )
    # Glue state and commands together and run the network.
    def forward(self, s, a):
        return self.net(torch.cat([s, a], -1))

# Train the plain network with the same recipe as NEO-T: Adam at 0.001, cosine schedule, batches of 512.
def train_plain(model, N, s, a, s2, steps, seed=0):
    torch.manual_seed(seed)
    X, A, Y = N.x(s), torch.from_numpy(a), N.y(s, s2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (512,))
        # No theta here: the plain network has to fit every episode with the same weights.
        loss = F.mse_loss(model(X[i], A[i]), Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    return model


# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
# ★ NEW: PART 7b: THE RECURRENT BASELINE - A PLAIN RNN
# No rules, links or theta. Its memory reads the raw command.
# It is repaired the ordinary way: fine-tuning (fine_tune above works for it as-is).
# Note: the old Plain network above has no memory, so error/accuracy/fine_tune in this file no longer work for it.
# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★

class PlainRNN(nn.Module):
    # width: the head's hidden width. 404 gives 359,797 parameters, within 0.1% of NEOTM's 359,682.
    def __init__(self, width=404, memory_dim=MEMORY):
        super().__init__() # nn.Module's own setup
        self.memory_dim = memory_dim # remember the memory size
        self.memory = nn.GRUCell(STATE + N_JOINTS, memory_dim) # the memory reads [s; a], the raw command
        self.head = nn.Sequential( # the head: [s; h_next] -> scaled change, three hidden layers like NEOT's mix
            nn.Linear(STATE + memory_dim, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, STATE),
        )
    # One step: update the memory with the command first, then predict from [s; h_next], so the prediction depends on a.
    def forward(self, s, a, h):
        h_next = self.memory(torch.cat([s, a], -1), h) # memory update from the state and the raw command
        return self.head(torch.cat([s, h_next], -1)), h_next # predicted change and next memory

# Train the plain RNN with the same recipe as train_neot: 16 chunks of 32 steps, Adam 0.001, cosine schedule.
def train_plain_rnn(model, N, s, a, s2, steps, seed=0):
    torch.manual_seed(seed) # repeatable batches
    X = N.x(s).reshape(-1, EPISODE, STATE) # scaled states as episodes
    A = torch.from_numpy(a).reshape(-1, EPISODE, N_JOINTS) # commands as episodes
    Y = N.y(s, s2).reshape(-1, EPISODE, STATE) # scaled targets as episodes
    opt = torch.optim.Adam(model.parameters(), lr=1e-3) # same optimiser
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) # same schedule
    for t in range(steps):
        e = torch.randint(0, len(X), (16,)) # 16 random episodes
        i = torch.randint(0, EPISODE - 32 + 1, (16,))[:, None] + torch.arange(32) # a 32-step chunk inside each
        h = torch.zeros(16, model.memory_dim) # memory starts at zero
        preds = []
        for k in range(32): # walk through the chunk in time order
            dz, h = model(X[e, i[:, k]], A[e, i[:, k]], h) # teacher forcing on the real state
            preds.append(dz)
        loss = F.mse_loss(torch.stack(preds, 1), Y[e[:, None], i]) # no theta penalty: it has no theta
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if t % 5000 == 0:
            print(f"step {t:6d}  loss {loss.item():.4f}", flush=True)
    return model



# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
# ★ NEW: PART 8: THE CONTROLLER AND CMA-ES
# a = tanh(U [z; h] + b), with U: 6 x 49 and b: 6, so 300 numbers.
# CMA-ES trains it inside the model's dream (or in the real world, for comparison).
# Reward = forward speed (state index 8) - 0.1 x |a|^2, over 200-step episodes.
# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★

import cma # CMA-ES (pip install cma)

CTRL_IN = STATE + MEMORY # the controller reads [z; h]: 17 + 32 = 49 numbers
CTRL_SIZE = N_JOINTS * CTRL_IN + N_JOINTS # 6 x 49 + 6 = 300 numbers


# Commands for a batch of controllers. params: one controller per row (B x 300). z: scaled states (B x 17). h: memory (B x 32).
def act(params, z, h):
    U = params[:, :N_JOINTS * CTRL_IN].view(-1, N_JOINTS, CTRL_IN) # each row's U (B x 6 x 49)
    b = params[:, N_JOINTS * CTRL_IN:] # each row's b (B x 6)
    return torch.tanh((U @ torch.cat([z, h], -1)[..., None]).squeeze(-1) + b) # a = tanh(U [z; h] + b)


# The scaling numbers as tensors, for rollouts.
def norm_tensors(N):
    return (torch.from_numpy(N.mean.astype(np.float32)), torch.from_numpy(N.std.astype(np.float32)),
            torch.from_numpy(N.delta_std.astype(np.float32)))


# Mean dream return of each controller. params: (P x 300). starts: (M x 17) real start states (raw).
# All P x M rollouts run together as one batch, entirely inside the model.
def dream_returns(model, N, params, starts, T=EPISODE):
    mean, std, dstd = norm_tensors(N) # scaling numbers
    P, M = len(params), len(starts) # candidates and start states
    prm = torch.as_tensor(np.asarray(params), dtype=torch.float32).repeat_interleave(M, 0) # each candidate once per start state
    s = torch.as_tensor(np.asarray(starts), dtype=torch.float32).repeat(P, 1) # each start state once per candidate (raw)
    h = torch.zeros(P * M, model.memory_dim) # memory starts at zero
    total = torch.zeros(P * M) # running return
    with torch.no_grad():
        for _ in range(T):
            z = (s - mean) / std # scaled state
            a = act(prm, z, h) # the controller's command
            dz, h = model(z, a, h) # the model's predicted change and next memory
            s = (s + dz * dstd).clamp(-1e3, 1e3) # the next raw state (kept finite if the model runs away)
            total += s[:, 8] - 0.1 * (a ** 2).sum(-1) # reward: forward speed minus command cost
    total = torch.nan_to_num(total, nan=-1e6) # a diverged dream counts as very bad
    return total.view(P, M).mean(1).numpy() # mean over start states, per candidate


# A real HalfCheetah with a change applied, exactly as record_play does it. Returns (env, motor order).
def make_env(change=None):
    env = gym.make("HalfCheetah-v5")
    order = np.arange(N_JOINTS)
    if change is not None:
        for j, scale in CHANGES[change].get("gear", {}).items():
            env.unwrapped.model.actuator_gear[j, 0] *= scale
        if "swap" in CHANGES[change]:
            i, j = CHANGES[change]["swap"]
            order[[i, j]] = order[[j, i]]
    return env, order


# Real start states: the first state of real episodes with the given seeds.
def start_states(seeds):
    env, _ = make_env()
    return np.stack([env.reset(seed=int(sd))[0] for sd in seeds]).astype(np.float32)


# Real returns: every candidate runs one episode per seed in the (changed) real world.
# The memory h is updated by the model from the real states and the chosen commands. Returns (P x M).
def real_returns(model, N, params, change, seeds, T=EPISODE):
    mean, std, _ = norm_tensors(N)
    P, M = len(params), len(seeds)
    envs = [make_env(change) for _ in range(P * M)] # one simulator per rollout
    prm = torch.as_tensor(np.asarray(params), dtype=torch.float32).repeat_interleave(M, 0)
    obs = np.stack([e.reset(seed=int(seeds[i % M]))[0] for i, (e, _) in enumerate(envs)]).astype(np.float32)
    h = torch.zeros(P * M, model.memory_dim)
    total = np.zeros(P * M)
    for _ in range(T):
        z = (torch.from_numpy(obs) - mean) / std # scaled real state
        with torch.no_grad():
            a = act(prm, z, h) # the controller's command
            _, h = model(z, a, h) # update the memory from the real state and the command
        a = a.numpy()
        obs = np.stack([e.step(a[i][order])[0] for i, (e, order) in enumerate(envs)]).astype(np.float32) # step every env
        total += obs[:, 8] - 0.1 * (a ** 2).sum(-1) # same reward as the dream
    return total.reshape(P, M)


# CMA-ES. fitness(X, generation) gives one score per row of X (higher is better).
# Returns the best controller found and the best score in each generation.
def cma_train(fitness, x0, seed, gens=100, pop=32, sigma=0.5):
    es = cma.CMAEvolutionStrategy(list(x0), sigma, {"popsize": pop, "seed": seed + 1, "verbose": -9})
    history = []
    for g in range(gens):
        X = np.array(es.ask()) # a new population of 32 controllers
        f = np.asarray(fitness(X, g), dtype=float) # score them
        es.tell(list(X), list(-f)) # pycma minimises, so give it minus the score
        history.append(float(f.max()))
    return np.array(es.result.xbest), history


# Train a controller inside the model's dream: 16 real start states, 200-step dreams, 100 generations.
# x0: the starting controller (zeros from scratch, or the pre-change controller to warm-start).
def train_in_dream(model, N, x0, seed, gens=100):
    starts = start_states(range(20000 + 100 * seed, 20000 + 100 * seed + 16))
    return cma_train(lambda X, g: dream_returns(model, N, X, starts), x0, seed, gens)


# Train a controller in the real (changed) world: 16 real episodes per candidate, new seeds each generation.
def train_in_real(model, N, x0, seed, change=None, gens=100):
    fitness = lambda X, g: real_returns(model, N, X, change, [10 ** 6 * (seed + 1) + 1000 * g + i for i in range(16)]).mean(1)
    return cma_train(fitness, x0, seed, gens)


# Score one controller in the real (changed) world: 20 fresh 200-step episodes.
def evaluate_real(model, N, params, change=None, n_eps=20):
    return real_returns(model, N, np.asarray(params)[None], change, [90000 + i for i in range(n_eps)])[0]

